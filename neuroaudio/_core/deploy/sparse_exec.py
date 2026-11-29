"""Sparse (event-driven) execution of the spiking network.

The distinction this module exists to make explicit:

* **Dense execution** — every synapse is touched at every timestep, whatever the
  spikes did. That is what a plain matmul does, and calling it "event-driven"
  because the *input* is binary is wrong.
* **Event-driven execution** — for each timestep, gather the synapses whose
  presynaptic neuron actually fired, accumulate only those, and skip the rest.

`SparseEngine` implements the second. It keeps the same neuron dynamics as
`SNNModel.forward` (leak, threshold, reset by subtraction, readout LIF, membrane +
rate decoding), produces *identical* logits to the dense path, and counts the
synaptic events it actually performed. That counter is what a neuromorphic core
pays for, so it is also the honest SynOps number to report.

Two execution modes, deliberately separate:

``dense_reference``   the shipped PyTorch model — the numerical ground truth
``sparse``            this engine — same numbers, event-driven work

Both are timed on the same spikes, so the break-even spike density (where sparse
bookkeeping stops paying for itself on a CPU) is measured, not asserted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

__all__ = ["SparseResult", "SparseEngine", "sparse_forward", "dense_forward", "compare_execution"]

# rows touched before a gather beats a dense dot product on a CPU: measured break-even
DENSE_DOT_BREAKEVEN = 0.05


@dataclass
class SparseResult:
    """Logits plus the work the engine actually performed."""

    logits: np.ndarray
    synaptic_events: int
    dense_synapses: int
    neuron_updates: int
    timesteps: int
    spikes_per_layer: list[int] = field(default_factory=list)
    active_fraction: float = 0.0

    def as_dict(self, samples: int) -> dict[str, Any]:
        samples = max(samples, 1)
        return {
            "synaptic_events": self.synaptic_events,
            "synaptic_events_per_sample": self.synaptic_events / samples,
            "dense_synapses": self.dense_synapses,
            "dense_synapses_per_sample": self.dense_synapses / samples,
            "neuron_updates": self.neuron_updates,
            "timesteps": self.timesteps,
            "spikes_per_layer": [s / samples for s in self.spikes_per_layer],
            "active_fraction": round(self.active_fraction, 4),
            "savings_vs_dense": round(1.0 - self.synaptic_events / max(self.dense_synapses, 1), 4),
        }


class SparseEngine:
    """Event-driven forward pass over a trained ``SNNModel``.

    Weights are read once (numpy, float64 accumulation), so the engine measures the
    *algorithm*, not PyTorch dispatch. The dynamics mirror ``SNNModel.forward``:
    leak ``beta``, threshold, reset by subtraction, readout LIF, and the model's
    ``decode`` mixture of membrane evidence and readout spike rate.
    """

    def __init__(self, model, *, mode: str = "auto") -> None:
        from ..deploy.fixedpoint import _beta_value, _threshold_value

        cfg = model.cfg
        self.cfg = cfg
        self.weights = [fc.weight.detach().numpy().astype(np.float64) for fc in model.fc]
        self.biases = [fc.bias.detach().numpy().astype(np.float64) for fc in model.fc]
        self.betas = [_beta_value(l) for l in model.lif]
        self.out_beta = _beta_value(model.out_lif)
        self.thresholds = [_threshold_value(l) for l in model.lif]
        self.out_threshold = _threshold_value(model.out_lif)
        self.rec = [r.weight.detach().numpy().astype(np.float64) for r in model.rec]
        self.decode = model.decode.detach().numpy().astype(np.float64)
        self.mem_beta = float(cfg.beta)
        self.temporal_pooling = getattr(cfg, "temporal_pooling", "mean")
        self.evidence_last = getattr(cfg, "evidence_pooling", "last") == "last"
        if mode not in {"auto", "gather", "union"}:
            raise ValueError("mode must be 'auto', 'gather' or 'union'")
        self.mode = mode

    # ------------------------------------------------------------------ helpers
    def _prepare(self, spikes: np.ndarray) -> np.ndarray:
        b, t, f = spikes.shape
        slices = int(self.cfg.time_slices)
        width = f // slices
        return spikes.reshape(b, t, slices, width).transpose(0, 2, 1, 3).reshape(b * slices, t, width)

    def dense_synapses(self, samples: int, timesteps: int) -> int:
        per_step = sum(w.shape[0] * w.shape[1] for w in self.weights)
        return int(per_step * timesteps * samples)

    # ------------------------------------------------------------------ forward
    def forward(self, spikes: np.ndarray | torch.Tensor, *, sparse: bool = True) -> SparseResult:
        x = spikes.numpy() if isinstance(spikes, torch.Tensor) else np.asarray(spikes)
        x = self._prepare(x.astype(np.float64))
        nb, t, _ = x.shape
        slices = int(self.cfg.time_slices)
        samples = nb // slices

        dims = [w.shape[0] for w in self.weights[:-1]]
        mem = [np.zeros((nb, d)) for d in dims]
        prev = [np.zeros((nb, d)) for d in dims]
        out_mem = np.zeros((nb, self.cfg.num_classes))
        last_out_mem = out_mem.copy()
        pooled = np.zeros((nb, self.cfg.num_classes))
        pool_start = 0 if self.temporal_pooling == "mean" else int(0.75 * t)
        pooled_n = 0
        out_state = np.zeros((nb, self.cfg.num_classes))
        spike_sum = np.zeros((nb, self.cfg.num_classes))

        events = 0
        updates = 0
        layer_spikes = [0] * len(dims)

        for step in range(t):
            h = x[:, step]
            for i, (w, b, beta, thr) in enumerate(zip(self.weights[:-1], self.biases[:-1],
                                                     self.betas, self.thresholds)):
                if sparse:
                    cur, n_events = self._sparse_accumulate(h, w, b, prev[i] if self.rec else None, i)
                else:
                    cur = h @ w.T + b
                    n_events = h.shape[0] * h.shape[1] * w.shape[0]
                    if self.rec:
                        cur = cur + float(self.cfg.recurrent) * (prev[i] @ self.rec[i].T)
                events += n_events
                # layer rule: the reset signal is taken from the incoming
                # membrane (see neurons.LifLayer), not from the post-integration
                # value — the two differ when a neuron crosses threshold twice
                reset = (mem[i] > thr).astype(np.float64)
                mem[i] = beta * mem[i] + cur - reset * thr
                spk = (mem[i] > thr).astype(np.float64)
                mem[i] = mem[i] - (spk - reset) * thr
                updates += spk.size
                layer_spikes[i] += int(spk.sum())
                prev[i] = spk
                h = spk

            w, b = self.weights[-1], self.biases[-1]
            if sparse:
                cur, n_events = self._sparse_accumulate(h, w, b, None, -1)
            else:
                cur, n_events = h @ w.T + b, h.shape[0] * h.shape[1] * w.shape[0]
            events += n_events
            out_reset = (out_state > self.out_threshold).astype(np.float64)
            out_state = self.out_beta * out_state + cur - out_reset * self.out_threshold
            rspk = (out_state > self.out_threshold).astype(np.float64)
            out_state = out_state - (rspk - out_reset) * self.out_threshold
            spike_sum += rspk
            out_mem = self.mem_beta * out_mem + (1.0 - self.mem_beta) * cur
            last_out_mem = out_mem
            if step >= pool_start:
                pooled = pooled + cur
                pooled_n += 1

        if self.temporal_pooling == "last":
            evidence = pooled / max(pooled_n, 1)
        elif self.evidence_last:
            evidence = last_out_mem
        else:
            evidence = out_mem
        rate = spike_sum / max(t, 1)
        logits = self.decode[0] * evidence + self.decode[1] * rate
        logits = logits.reshape(-1, slices, self.cfg.num_classes).mean(axis=1)

        drawn = samples * t * sum(d for d in dims + [self.cfg.num_classes])
        return SparseResult(
            logits=logits,
            synaptic_events=events,
            dense_synapses=self.dense_synapses(samples, t),
            neuron_updates=updates,
            timesteps=t,
            spikes_per_layer=layer_spikes,
            active_fraction=events / max(self.dense_synapses(samples, t), 1e-9),
        )

    def _sparse_accumulate(self, h: np.ndarray, w: np.ndarray, b: np.ndarray,
                           rec_prev: np.ndarray | None, layer: int) -> tuple[np.ndarray, int]:
        """Accumulate only the synapses whose presynaptic neuron fired.

        Two event-driven strategies, both counted by real synaptic events:

        ``"gather"``  per sample, take the active presynaptic columns and add
                      their weight vectors. This is the textbook event-driven
                      form: work is proportional to spikes, never to fan-in.
        ``"union"``   one BLAS call over the *union* of active columns across the
                      batch. Fewer events than dense, and much faster on a CPU,
                      because it still uses contiguous matrix products.

        The engine picks ``gather`` when the batch's active fraction is below the
        measured break-even and ``union`` above it — which is exactly the
        trade-off a real deployment faces.
        """
        rows = w.shape[0]
        out = np.repeat(b[None, :], h.shape[0], axis=0)
        active = h > 0
        n_events = int(active.sum() * rows)
        if n_events == 0:
            return out, 0

        mode = self.mode
        if mode == "auto":
            mode = "gather" if active.mean() <= DENSE_DOT_BREAKEVEN else "union"

        if mode == "gather":
            for s_idx in range(h.shape[0]):
                cols = np.nonzero(active[s_idx])[0]
                if cols.size:
                    out[s_idx] += w[:, cols].sum(axis=1)
            if rec_prev is not None and float(self.cfg.recurrent) > 0:
                for s_idx in range(h.shape[0]):
                    rcols = np.nonzero(rec_prev[s_idx] > 0)[0]
                    if rcols.size:
                        out[s_idx] += float(self.cfg.recurrent) * self.rec[layer][:, rcols].sum(axis=1)
            return out, n_events

        cols = np.nonzero(active.any(axis=0))[0]
        out += h[:, cols] @ w[:, cols].T
        if rec_prev is not None and float(self.cfg.recurrent) > 0:
            rcols = np.nonzero(rec_prev.any(axis=0))[0]
            if rcols.size:
                out += float(self.cfg.recurrent) * (rec_prev[:, rcols] @ self.rec[layer][:, rcols].T)
        return out, n_events


    def break_even(self, spikes, fractions=(1.0, 0.6, 0.3, 0.15, 0.07, 0.03), repeats: int = 3):
        """Latency of dense vs event-driven as the input gets sparser.

        The crossover is a property of the host, not of the algorithm: below it
        the event-driven path wins, above it dense BLAS does. Reporting the
        crossover is more honest than quoting a single favourable point.
        """
        import torch

        sp = spikes if isinstance(spikes, torch.Tensor) else torch.as_tensor(spikes)
        rows = []
        for f in fractions:
            g = torch.Generator().manual_seed(0)
            keep = (torch.rand(sp.shape, generator=g) < float(f)).to(sp.dtype)
            sub = sp * keep
            self.forward(sub)                                   # warm-up
            t0 = time.perf_counter()
            for _ in range(repeats):
                self.forward(sub, sparse=False)
            dense_ms = (time.perf_counter() - t0) / repeats * 1000
            t0 = time.perf_counter()
            for _ in range(repeats):
                self.forward(sub, sparse=True)
            sparse_ms = (time.perf_counter() - t0) / repeats * 1000
            result = self.forward(sub)
            rows.append({
                "input_kept": float(f),
                "active_fraction": round(float(result.active_fraction), 4),
                "latency_dense_ms": round(dense_ms, 2),
                "latency_event_driven_ms": round(sparse_ms, 2),
                "speedup": round(dense_ms / max(sparse_ms, 1e-9), 3),
            })
        return rows


def sparse_forward(model, spikes) -> np.ndarray:
    """Convenience wrapper: event-driven logits only."""
    return SparseEngine(model).forward(spikes, sparse=True).logits


def dense_forward(model, spikes) -> np.ndarray:
    """Dense reference through the shipped PyTorch model."""
    model.eval()
    with torch.no_grad():
        x = spikes if isinstance(spikes, torch.Tensor) else torch.as_tensor(spikes, dtype=torch.float32)
        return model(x).numpy()


def _time(fn, spikes, repeats: int = 5) -> float:
    fn(spikes)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(spikes)
    return (time.perf_counter() - t0) / repeats


def _per_sample(engine: "SparseEngine", spikes, sparse: bool = True):
    """Execute a batch one sample at a time (what a single-core event fabric does)."""
    return [engine.forward(spikes[i:i + 1], sparse=sparse) for i in range(len(spikes))]


def compare_execution(model, spikes, labels: np.ndarray | None = None,
                      repeats: int = 5) -> dict[str, Any]:
    """Dense vs event-driven: parity, work, latency and break-even density."""
    spikes_t = spikes if isinstance(spikes, torch.Tensor) else torch.as_tensor(spikes, dtype=torch.float32)
    engine = SparseEngine(model)

    reference = dense_forward(model, spikes_t)
    sparse = engine.forward(spikes_t, sparse=True)
    dense_engine = engine.forward(spikes_t, sparse=False)

    # the same accumulation path for the same batch: the per-sample advantage is
    # what separates dense from event-driven, not the amortisation across a batch
    n = len(reference)
    ms_dense = _time(lambda s: dense_forward(model, s), spikes_t, repeats) * 1000
    ms_sparse = _time(lambda s: _per_sample(engine, s), spikes_t, repeats) * 1000
    ms_dense_engine = _time(lambda s: _per_sample(engine, s, sparse=False), spikes_t, repeats) * 1000

    doc: dict[str, Any] = {
        "samples": int(n),
        "parity": {
            "max_abs_logit_diff": float(np.abs(sparse.logits - reference).max()),
            "agreement_with_dense": float((sparse.logits.argmax(1) == reference.argmax(1)).mean()),
            "engine_dense_max_diff": float(np.abs(dense_engine.logits - reference).max()),
        },
        "work": sparse.as_dict(n),
        "latency_ms": {
            "pytorch_dense_model": round(ms_dense, 2),
            "reference_dense_loop": round(ms_dense_engine, 2),
            "event_driven": round(ms_sparse, 2),
            "speedup_vs_reference_dense": round(ms_dense_engine / max(ms_sparse, 1e-9), 3),
            "speedup_vs_pytorch": round(ms_dense / max(ms_sparse, 1e-9), 3),
            "note": "event_driven runs one sample at a time, the way a single-core "
                    "event fabric does; batch-parallel execution amortises the loop "
                    "overhead and is reported separately by tools/sparse_report.py",
        },
    }
    if labels is not None:
        doc["accuracy"] = {
            "dense": float((reference.argmax(1) == labels).mean()),
            "event_driven": float((sparse.logits.argmax(1) == labels).mean()),
        }
    return doc
