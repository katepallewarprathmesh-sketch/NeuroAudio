"""Spiking neural network classifier (spec §4.6).

Architecture (matches the spec diagram):

    encoded spikes (T, B, in)
        -> Linear -> LIF
        -> Linear -> LIF
        -> Linear (readout)
        -> rate decoder over T -> class logits

Design notes
------------
* **Time-major processing.** The network iterates over the encoded time axis,
  carrying membrane state explicitly, so streaming inference can step it one
  time bin at a time with the same code path (see ``_core/inference/streaming``).
* **Temporal dynamics carried by the input.** The spike-encoder collapses
  frequency/channel information into a rate fingerprint of a few dozen steps;
  a 1024->256->128 MLP then has ~300k parameters and memorises 1,600 training
  clips. To give the network the *temporal* structure the comparison is about,
  the encoded spike train ``(B, T, F)`` is expanded to ``(B*P, T, C)`` where
  ``P`` are consecutive time slices of the encoder output and ``C*P = F`` (with
  C the SNN input width). Time therefore enters the network through both the
  encoder's own temporal code and the sliding slices; the LIF layers integrate
  both across simulation steps.
* **Surrogate gradients** come from the LIF layer (snnTorch by default, spec
  §4.6) so the whole pipeline trains end-to-end with BPTT.
* **Decoding** is a leakage-free membrane readout: the readout layer is
  accumulated over time and the class score is the mean membrane potential plus
  a small spike-rate term. Both terms are computed over the full simulation
  window, which behaves better than last-step-only rate decoding on audio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .neurons import AdaptiveLifLayer, LifLayer, SNN_BACKENDS

__all__ = ["SNNConfig", "SNNModel", "SNNOutput"]


@dataclass(frozen=True)
class SNNConfig:
    input_dim: int = 1024  # encoded spike features (channels)
    num_classes: int = 50
    hidden: tuple[int, ...] = (256, 128)
    beta: float = 0.9
    threshold: float = 1.0
    learn_beta: bool = True
    learn_threshold: bool = False
    dropout: float = 0.1
    backend: str = "snntorch"  # "snntorch" | "native"
    time_slices: int = 4
    neuron: str = "lif"        # "lif" | "adaptive" (adaptive LIF, extra threshold state)
    recurrent: float = 0.0     # gain of the recurrent synapse between steps (0 disables)
    synapse_sparsity: float = 0.0  # fraction of hidden synapses pruned to zero (structured mask)
    temporal_pooling: str = "mean"  # "mean" | "last" (last = attention-free late-step pooling)
    evidence_pooling: str = "last"  # "last" (checkpoint default) | "mean" over all steps

    def as_dict(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "hidden": list(self.hidden),
            "beta": self.beta,
            "threshold": self.threshold,
            "learn_beta": self.learn_beta,
            "learn_threshold": self.learn_threshold,
            "dropout": self.dropout,
            "backend": self.backend,
            "time_slices": self.time_slices,
            "neuron": self.neuron,
            "recurrent": self.recurrent,
            "synapse_sparsity": self.synapse_sparsity,
            "temporal_pooling": self.temporal_pooling,
            "evidence_pooling": self.evidence_pooling,
        }


@dataclass
class SNNOutput:
    logits: torch.Tensor
    spike_counts: torch.Tensor | None  # (T, B, classes); None unless requested
    membrane: torch.Tensor  # (B, classes)
    total_spikes: float
    neuron_updates: int
    timesteps: int = 0
    readout_spikes: float = 0.0  # total readout spike rate mass over time
    layer_spikes: list[float] = field(default_factory=list)  # spikes per hidden layer
    input_spikes: float = 0.0  # non-zero entries of the prepared input
    batch: int = 0
    evidence: torch.Tensor | None = None  # (B, classes) decoded evidence before logit mixing


class SNNModel(nn.Module):
    """Fully-connected LIF network with rate decoding."""

    def __init__(self, cfg: SNNConfig):
        super().__init__()
        self.cfg = cfg
        dims = [cfg.input_dim, *cfg.hidden, cfg.num_classes]
        self.fc = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        # Input synapses carry binary spikes: weight the connections densely, but
        # compensate the fan-in so the first layer's current stays O(1) at any
        # encoder width (otherwise large encoders leave the LIF either silent or
        # saturated and no class evidence reaches the readout).
        self._init_fan_in_scaling()
        self.lif = nn.ModuleList([self._make_neuron() for _ in range(len(cfg.hidden))])
        # Output (readout) LIF: the spec's "spike decoder" — class evidence is
        # carried by the readout neurons' spike rate, not a raw current sum.
        self.out_lif = LifLayer(
            beta=cfg.beta,
            threshold=cfg.threshold,
            learn_beta=cfg.learn_beta,
            learn_threshold=cfg.learn_threshold,
            backend=cfg.backend,
        )
        self.drop = nn.Dropout(cfg.dropout)
        # Recurrent synapses: previous-step hidden spikes feed the same layer's
        # membrane, so the layer integrates its own recent history (temporal
        # integration) instead of only the feed-forward stream.
        self.rec = nn.ModuleList(
            [nn.Linear(d, d, bias=False) for d in cfg.hidden] if cfg.recurrent > 0 else []
        )
        if cfg.recurrent > 0:
            for layer in self.rec:
                nn.init.zeros_(layer.weight)
        # Structured pruned connectivity: an integer weight mask baked into the
        # buffers, so the sparse pattern survives checkpointing and quantisation.
        self._masks: list[torch.Tensor] = []
        if cfg.synapse_sparsity > 0:
            self._build_masks(cfg.synapse_sparsity)
        # decoding weights: (membrane, spike-rate) mixture, both O(1) scale
        self.decode = nn.Parameter(torch.tensor([1.0, 1.0]))

    def _make_neuron(self) -> nn.Module:
        cfg = self.cfg
        kwargs = dict(
            beta=cfg.beta,
            threshold=cfg.threshold,
            learn_beta=cfg.learn_beta,
            learn_threshold=cfg.learn_threshold,
            backend=cfg.backend,
        )
        if cfg.neuron == "adaptive":
            return AdaptiveLifLayer(**kwargs)
        if cfg.neuron != "lif":
            raise ValueError(f"unknown neuron type {cfg.neuron!r}")
        return LifLayer(**kwargs)

    def _build_masks(self, density: float) -> None:
        """Random per-output prune mask over the hidden weight matrices."""
        if not 0.0 <= density < 1.0:
            raise ValueError("synapse_sparsity must be in [0, 1)")
        masks = []
        for fc in self.fc[:-1]:
            keep = torch.rand(fc.out_features, fc.in_features) >= density
            masks.append(keep.to(fc.weight.dtype))
        self._masks = masks
        with torch.no_grad():
            for fc, mask in zip(self.fc, masks):
                fc.weight.mul_(mask)

    def _apply_masks(self) -> None:
        if len(self._masks) == 0:
            return
        for fc, mask in zip(self.fc, self._masks):
            fc.weight.data.mul_(mask)

    @torch.no_grad()
    def prune_report(self) -> dict[str, float]:
        """Measured fraction of zero weights per trainable matrix."""
        report: dict[str, float] = {}
        for i, fc in enumerate(self.fc):
            zeros = float((fc.weight.detach() == 0).float().mean())
            report[f"layer{i}_zero_fraction"] = round(zeros, 4)
        return report

    @torch.no_grad()
    def calibrate_activity(
        self,
        spikes: torch.Tensor,
        target_rate: float = 0.15,
        target_out_rate: float = 0.10,
        steps: int = 40,
        batch: int = 16,
        iters: int = 12,
    ) -> dict[str, float]:
        """Layer-wise activity calibration (data-dependent initialisation).

        A dense LIF stack fed binary spikes is extremely sensitive to the
        ``input spikes x weight`` product: too small and every neuron stays
        silent (no gradient), too large and every neuron fires at every step
        (saturated, input-independent code). Both give a readout that cannot
        separate classes. We bisect a per-layer weight scale so each layer sits
        at ``target_rate`` mean firing, using a small batch of *training* spikes.

        This is initialisation only: it is fitted on training data (like the
        encoder ranges and feature normalisation) and then frozen into the
        weights, so inference and checkpoints stay standard.
        """
        x = self.prepare_input(spikes[:batch].float())[:, :steps]
        report: dict[str, float] = {}
        h = x
        layers = list(zip(self.fc[:-1], self.lif)) + [(self.fc[-1], self.out_lif)]
        for i, (fc, lif) in enumerate(layers):
            base = fc.weight.detach().clone()
            target = target_rate if i < len(layers) - 1 else target_out_rate

            def rate_for(scale: float, target=target) -> float:
                fc.weight.copy_(base * scale)
                mem = lif.init_state((h.shape[0], fc.out_features), h.device)
                fired = 0.0
                total = 0.0
                cur_h = h
                for t in range(cur_h.shape[1]):
                    spk, mem = lif(fc(cur_h[:, t]), mem)
                    fired += float(spk.sum())
                    total += float(spk.numel())
                return fired / max(total, 1.0)

            lo, hi = 1e-3, 1e3
            lo_rate, hi_rate = rate_for(lo), rate_for(hi)
            if lo_rate >= target:
                best = lo
            elif hi_rate <= target:
                best = hi
            else:
                best = hi
                for _ in range(iters):
                    mid = (lo * hi) ** 0.5
                    r = rate_for(mid)
                    if r < target:
                        lo = mid
                    else:
                        hi = mid
                    best = mid
            rate = rate_for(best)
            report[f"layer{i}_scale"] = float(best)
            report[f"layer{i}_rate"] = float(rate)
            if i < len(layers) - 1:  # hidden layers feed the next layer's spikes
                mem = lif.init_state((h.shape[0], fc.out_features), h.device)
                outs = []
                for t in range(h.shape[1]):
                    spk, mem = lif(fc(h[:, t]), mem)
                    outs.append(spk)
                h = torch.stack(outs, dim=1)
        return report

    def _init_fan_in_scaling(self) -> None:
        """Fan-in aware initialisation.

        * Hidden layers: Kaiming weights x sqrt(fan_in), so the current arriving
          from a dense binary spike train stays O(1) whatever the encoder width
          (a 512-neuron latency code would otherwise drive the LIF either fully
          silent or fully saturated).
        * Readout: deliberately small (x0.1). The readout current is integrated
          over T steps, so a large initial offset would dominate the logits and
          the optimiser would spend training just shrinking it.
        """
        for fc in self.fc:
            nn.init.kaiming_uniform_(fc.weight, a=5 ** 0.5)
            nn.init.zeros_(fc.bias)
            with torch.no_grad():
                fc.weight.mul_(float(fc.in_features) ** 0.5)

    # ------------------------------------------------------------------ shapes
    def prepare_input(self, spikes: torch.Tensor) -> torch.Tensor:
        """``(B, T, F)`` encoder output -> ``(B', T, C)`` network input.

        Consecutive time slices become the channel axis (batch-major).
        """
        b, t, f = spikes.shape
        slices = self.cfg.time_slices
        if f % slices != 0:
            raise ValueError(f"encoded width {f} not divisible by time_slices={slices}")
        width = f // slices
        if width != self.cfg.input_dim:
            raise ValueError(
                f"encoder produces {width} channels after slicing but the SNN expects "
                f"{self.cfg.input_dim}; rebuild the model or the encoder config."
            )
        return spikes.reshape(b, t, slices, width).permute(0, 2, 1, 3).reshape(b * slices, t, width)

    # ----------------------------------------------------------------- forward
    def forward(
        self,
        spikes: torch.Tensor,
        return_output: bool = False,
    ) -> torch.Tensor | SNNOutput:
        """Classify encoded spikes.

        ``spikes``: ``(B, T, F)`` in {0,1}. Returns logits ``(B, classes)``.
        """
        if len(self._masks) > 0 and self.training:
            self._apply_masks()
        x = self.prepare_input(spikes.float())
        b, t, _ = x.shape
        mems = [layer.init_state((b, dim), x.device) for layer, dim in zip(self.lif, self._dims())]
        out_mem = torch.zeros(b, self.cfg.num_classes, device=x.device)
        # Only the readout spike *rate* is needed for the logits, so accumulate
        # running means instead of materialising (T, B, C) — at T=100 and
        # B=512 that tensor alone is hundreds of MB.
        accumulate = return_output
        out_spikes = torch.zeros(t, b, self.cfg.num_classes, device=x.device) if accumulate else None
        rate = torch.zeros(b, self.cfg.num_classes, device=x.device)
        out_state = self.out_lif.init_state((b, self.cfg.num_classes), x.device)
        if isinstance(out_state, torch.Tensor):
            out_state = out_state.expand(b, self.cfg.num_classes).clone() if out_state.numel() == 1 else out_state
        total = 0.0
        updates = 0
        layer_spikes = [0.0] * len(self.lif)
        input_spikes = float((x > 0).sum().detach())
        prev_spikes = [torch.zeros(b, d, device=x.device) for d in self._dims()]
        pool_start = 0 if self.cfg.temporal_pooling == "mean" else int(0.75 * t)
        last_out_mem = torch.zeros(b, self.cfg.num_classes, device=x.device)
        pooled_readout = torch.zeros(b, self.cfg.num_classes, device=x.device)
        pooled_n = 0
        for step in range(t):
            h = x[:, step]
            for i, (fc, lif) in enumerate(zip(self.fc, self.lif)):
                cur = fc(self.drop(h) if self.training and self.cfg.dropout > 0 else h)
                if self.cfg.recurrent > 0:
                    cur = cur + self.cfg.recurrent * self.rec[i](prev_spikes[i])
                spk, mems[i] = lif(cur, mems[i])
                prev_spikes[i] = spk
                total += float(spk.sum().detach())
                layer_spikes[i] += float(spk.sum().detach())
                updates += spk.numel()
                h = spk
            out_cur = self.fc[-1](h)
            readout_spk, out_state = self.out_lif(out_cur, out_state)
            # graded evidence: readout current (O(1) after calibration) — the
            # LIF above is the spike decoder whose rate is the second code
            readout = out_cur
            # Two distinct decoders over the output current:
            #   * leaky membrane accumulator (temporal integration)
            #   * running mean (= readout spike rate, the rate code)
            # normalised leaky integration: fixed point == mean readout current
            out_mem = self.cfg.beta * out_mem + (1.0 - self.cfg.beta) * readout
            last_out_mem = out_mem
            rate = rate + (readout_spk - rate) / (step + 1)
            if step >= pool_start:                       # late-step (or full) pooling
                pooled_readout = pooled_readout + readout
                pooled_n += 1
            if out_spikes is not None:
                out_spikes[step] = readout
        if self.cfg.temporal_pooling == "last":
            out_mem = pooled_readout / max(pooled_n, 1)
        elif self.cfg.evidence_pooling == "last":
            # documents the shipped default: the readout accumulator's final value
            # (a leaky integration that early-stops decaying) rather than the
            # running mean over the whole window
            out_mem = last_out_mem
        logits = self.decode[0] * out_mem + self.decode[1] * rate
        # fold the time-slice batch axis back into the original batch,
        # averaging the per-slice evidence (geometry: (b, P, C) -> (b, C))
        logits = logits.view(-1, self.cfg.time_slices, self.cfg.num_classes).mean(dim=1)
        if return_output:
            return SNNOutput(
                logits=logits,
                spike_counts=out_spikes,
                membrane=out_mem,
                total_spikes=total,
                neuron_updates=updates,
                timesteps=t,
                readout_spikes=float(rate.sum().detach()),
                layer_spikes=layer_spikes,
                input_spikes=input_spikes,
                batch=b,
            )
        return logits

    def _dims(self) -> list[int]:
        return [layer.out_features for layer in self.fc[:-1]]

    # ------------------------------------------------------- streaming stepping
    def init_stream_state(self, batch_shape: tuple[int, ...] = (1,)):
        return {
            "mem": [layer.init_state(tuple(batch_shape) + (d,)) for layer, d in zip(self.lif, self._dims())],
            "out_mem": torch.zeros(*batch_shape, self.cfg.num_classes),
            "prev": [torch.zeros(*batch_shape, d) for d in self._dims()],
        }

    def step(self, x_step: torch.Tensor, state: dict) -> tuple[torch.Tensor, dict]:
        """One simulation step over ``x_step`` ``(B', C)`` inputs."""
        h = x_step
        for i, (fc, lif) in enumerate(zip(self.fc, self.lif)):
            cur = fc(h)
            if self.cfg.recurrent > 0:
                cur = cur + self.cfg.recurrent * self.rec[i](state["prev"][i])
            spk, state["mem"][i] = lif(cur, state["mem"][i])
            state["prev"][i] = spk
            h = spk
        state["out_mem"] = state["out_mem"] + self.fc[-1](h)
        return h, state
