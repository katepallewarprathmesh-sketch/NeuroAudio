"""Fixed-point inference backend for the spiking network.

The neuron contract on a neuromorphic core is small and integer friendly::

    mem <- (beta_q * mem) >> SCALE + x_q        # leak + integrate
    spk <- mem >= theta_q                       # compare
    mem <- mem - spk * theta_q                  # reset by subtraction

Every quantity here (``mem``, ``x_q``, ``theta_q``, ``beta_q``) is an integer.
This module implements that path in NumPy over the *same* trained parameters the
float model uses, so the accuracy cost of integer neuron states is measured
rather than assumed.

Three pieces
------------
``FixedPointConfig``   bit widths, weight/state/decay precision, overflow policy
``fixed_point_forward`` one clip through the integer datapath -> logits
``compare_precisions``  float vs int8-weights/int16-state vs lower precision

The forward pass deliberately mirrors :meth:`SNNModel.forward` (prepare input,
per-step LIF recurrence, membrane + rate decoding, time-slice averaging); a drift
between the two implementations shows up immediately as a parity failure in
``tests/test_fixed_point.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

__all__ = [
    "FixedPointConfig",
    "quantize_weights",
    "fixed_point_forward",
    "compare_precisions",
    "to_deployable",
]


@dataclass(frozen=True)
class FixedPointConfig:
    """Numeric format of the inference datapath."""

    weight_bits: int = 8         # symmetric signed weights
    state_bits: int = 16         # membrane + adaptation state
    decay_bits: int = 8          # beta as a fraction of 1 << decay_bits
    act_bits: int = 8            # input current precision (spikes are 0/1 anyway)
    per_channel: bool = True     # one weight scale per output channel
    clamp_overflow: bool = True  # saturate instead of wrapping on overflow
    headroom: float = 8.0        # state range as a multiple of the firing threshold

    def as_dict(self) -> dict[str, Any]:
        return {
            "weight_bits": self.weight_bits,
            "state_bits": self.state_bits,
            "decay_bits": self.decay_bits,
            "act_bits": self.act_bits,
            "per_channel": self.per_channel,
            "overflow": "saturate" if self.clamp_overflow else "wrap",
            "headroom": self.headroom,
        }


def quantize_weights(weights: np.ndarray, cfg: FixedPointConfig) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric integer weights plus their scales (per output channel or global)."""
    qmax = float(2 ** (cfg.weight_bits - 1) - 1)
    if cfg.per_channel:
        scale = np.abs(weights.reshape(weights.shape[0], -1)).max(axis=1) / qmax
        scale = np.where(scale > 0, scale, 1.0)
        q = np.rint(weights / scale[:, None]).clip(-qmax, qmax)
    else:
        s = float(np.abs(weights).max()) / qmax or 1.0
        scale = np.full(weights.shape[0], s)
        q = np.rint(weights / s).clip(-qmax, qmax)
    return q.astype(np.int64), scale


def _saturate(x: np.ndarray, bits: int) -> np.ndarray:
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return np.clip(x, lo, hi)


def to_deployable(model):
    """Return a state-identical copy of ``model`` on the native back-end.

    Deployment exports must not depend on a library's internal state handling.
    snnTorch's ``Leaky`` keeps the membrane inside the module and compresses a
    learnable decay, so re-implementing its exact arithmetic outside snnTorch is
    fragile. The native back-end implements the *same* documented dynamics
    (checked in ``tests/test_models.py``) with the state owned by the caller,
    which is what a fixed-point exporter needs. Copying the trained weights into
    that back-end changes no parameters and makes the integer path verifiable.
    """
    from ..models.snn import SNNModel

    cfg = model.cfg
    if getattr(cfg, "backend", "native") == "native":
        return model
    clone = SNNModel(
        type(cfg)(**{**cfg.as_dict(), "hidden": tuple(cfg.hidden), "backend": "native"})
    )
    state = {k: v for k, v in model.state_dict().items()}
    clone.load_state_dict(state, strict=False)
    # copy any decay/threshold values that live inside the back-end modules
    for src, dst in zip(model.lif, clone.lif):
        if type(src).__name__ == "AdaptiveLifLayer":
            dst.load_state_dict(src.state_dict())   # adaptation params are plain modules
            continue
        for attr in ("beta", "threshold"):
            raw = getattr(_impl_of(src), attr, None)
            if raw is not None:
                value = float(raw.detach()) if hasattr(raw, "detach") else float(raw)
                current = getattr(dst, attr)
                if isinstance(current, torch.nn.Parameter):
                    current.data.fill_(min(max(value, 1e-4), 1 - 1e-4))
                else:
                    setattr(dst, attr, min(max(value, 1e-4), 1 - 1e-4))
    for attr in ("beta", "threshold"):
        raw = getattr(_impl_of(model.out_lif), attr, None)
        if raw is not None:
            value = float(raw.detach()) if hasattr(raw, "detach") else float(raw)
            current = getattr(clone.out_lif, attr)
            if isinstance(current, torch.nn.Parameter):
                current.data.fill_(min(max(value, 1e-4), 1 - 1e-4))
            else:
                setattr(clone.out_lif, attr, min(max(value, 1e-4), 1 - 1e-4))
    clone.eval()
    return clone


def _impl_of(layer):
    return getattr(layer, "_impl", None) or layer


def _beta_value(layer) -> float:
    """Membrane decay actually used by the layer, whatever the back-end.

    ``LifLayer`` with ``learn_beta=True`` keeps decay inside the snnTorch
    implementation, so reading ``layer.beta`` would return the *initial* value
    and quietly run a different network. Always go through ``_impl`` when it
    exists.
    """
    impl = getattr(layer, "_impl", None)
    if impl is not None and hasattr(impl, "beta"):
        raw = float(impl.beta.detach()) if hasattr(impl.beta, "detach") else float(impl.beta)
        # snnTorch applies ``beta.clamp(0, 1)`` in its state update, and a
        # learnable beta can be driven above 1 (i.e. no leak at all). The
        # exporter must apply the same clamp or it exports a different network.
        return min(max(raw, 0.0), 1.0)
    raw = getattr(layer, "beta", 0.9)
    return float(raw.detach()) if hasattr(raw, "detach") else float(raw)


def _threshold_value(layer) -> float:
    impl = getattr(layer, "_impl", None)
    if impl is not None and hasattr(impl, "threshold"):
        return float(impl.threshold.detach()) if hasattr(impl.threshold, "detach") else float(impl.threshold)
    raw = getattr(layer, "threshold", 1.0)
    return float(raw.detach()) if hasattr(raw, "detach") else float(raw)


def _extract(model) -> dict[str, Any]:
    """Pull the trained parameters out of an ``SNNModel`` (read-only)."""
    cfg = model.cfg
    layers = [fc.weight.detach().numpy().copy() for fc in model.fc]
    biases = [fc.bias.detach().numpy().copy() for fc in model.fc]
    betas = [_beta_value(l) for l in model.lif]
    thresholds = [_threshold_value(l) for l in model.lif]
    out_beta = _beta_value(model.out_lif)
    out_threshold = _threshold_value(model.out_lif)
    rec = [r.weight.detach().numpy().copy() for r in model.rec] if len(model.rec) else None
    return {
        "cfg": cfg,
        "weights": layers,
        "biases": biases,
        "betas": betas,
        "thresholds": thresholds,
        "out_threshold": out_threshold,
        "out_beta": out_beta,
        "rec_weights": rec,
        "decode": model.decode.detach().numpy().copy(),
    }


def _adaptation(model, cfg) -> tuple[float, float] | None:
    if getattr(cfg, "neuron", "lif") != "adaptive":
        return None
    layer = model.lif[0]
    rho = float(layer.rho.detach()) if isinstance(layer.rho, torch.nn.Parameter) else float(layer.rho)
    inc = (float(layer.adapt_increment.detach())
           if isinstance(layer.adapt_increment, torch.nn.Parameter) else float(layer.adapt_increment))
    return rho, inc


def fixed_point_forward(
    model,
    spikes: np.ndarray | torch.Tensor,
    cfg: FixedPointConfig | None = None,
) -> np.ndarray:
    """Run one batch of encoded spikes through the integer datapath.

    ``spikes``: ``(B, T, F)`` binary encoder output, same layout the float model
    consumes. Returns float32 logits ``(B, classes)`` decoded from the integer
    membrane and rate accumulators.
    """
    cfg = cfg or FixedPointConfig()
    p = _extract(model)
    snn = p["cfg"]
    x = torch.as_tensor(spikes).float().numpy() if isinstance(spikes, torch.Tensor) else np.asarray(spikes, dtype=np.float32)
    b, t, f = x.shape
    slices = int(snn.time_slices)
    if f % slices:
        raise ValueError("encoded width must be divisible by time_slices")
    width = f // slices
    x = x.reshape(b, t, slices, width).transpose(0, 2, 1, 3).reshape(b * slices, t, width)

    # one state unit = threshold / (2^(bits-1) - 1) x headroom: the membrane can
    # reach `headroom` thresholds before saturating, and the threshold itself is
    # an exact integer in these units
    state_scale = float(2 ** (cfg.state_bits - 1) - 1) / max(cfg.headroom, 1.0)
    int_weights = []
    for w, b in zip(p["weights"], p["biases"]):
        q, scale = quantize_weights(w, cfg)
        # keep the integer weights, carry the real scale into the fixed-point
        # accumulator: this is exactly what a per-layer scale register does.
        # Biases are trained too — a datapath without them is a different network.
        int_weights.append((q, scale, b.astype(np.float64)))
    act_scale = state_scale   # currents and membrane share one fixed-point unit
    decay_q = [int(round(beta * (2 ** cfg.decay_bits - 1))) for beta in p["betas"]]
    decay_q_out = int(round(p["out_beta"] * (2 ** cfg.decay_bits - 1)))
    # the temporal-integration accumulator is the documented beta, while the
    # readout LIF above it carries its own (learned) decay
    mem_beta = float(getattr(p["cfg"], "beta", p["out_beta"]))
    decay_q_mem = int(round(mem_beta * (2 ** cfg.decay_bits - 1)))
    theta_q = [max(int(round(th * state_scale)), 1) for th in p["thresholds"]]
    out_theta = max(int(round(p["out_threshold"] * state_scale)), 1)
    dmax = 2 ** cfg.decay_bits - 1

    adapt = _adaptation(model, snn)
    rho_q = int(round(adapt[0] * dmax)) if adapt else 0
    inc_q = int(round(adapt[1])) if adapt else 0

    nb = x.shape[0]
    dims = [w.shape[0] for w in p["weights"]]
    mem = [np.zeros((nb, d), dtype=np.int64) for d in dims]
    ad = [np.zeros((nb, d), dtype=np.int64) for d in dims]
    prev = [np.zeros((nb, d), dtype=np.int64) for d in dims]
    out_mem = np.zeros((nb, int(snn.num_classes)), dtype=np.int64)
    out_state = np.zeros((nb, int(snn.num_classes)), dtype=np.int64)
    spike_sum = np.zeros((nb, int(snn.num_classes)), dtype=np.int64)
    rec = p["rec_weights"]
    rec_gain = float(snn.recurrent)

    rec_q = [(quantize_weights(r, cfg) if r is not None else None) for r in (rec or [])]
    for step in range(t):
        # input codes are already binary; the datapath keeps them as 0/1 integers
        h = (x[:, step] > 0.5).astype(np.int64)
        for i, (q, scale, bias) in enumerate(int_weights[:-1]):
            cur = h.astype(np.float64) @ q.T.astype(np.float64)      # integer MACs
            cur = cur * scale[None, :] + bias[None, :]               # i32 accumulate -> real current
            if rec_q and rec_gain > 0:
                rq, rscale = rec_q[i][0], rec_q[i][1]
                cur = cur + rec_gain * (prev[i].astype(np.float64) @ rq.T) * rscale[None, :]
            cur_q = np.rint(cur * act_scale).astype(np.int64)
            mem[i] = (decay_q[i] * mem[i]) // dmax + cur_q
            if cfg.clamp_overflow:
                mem[i] = _saturate(mem[i], cfg.state_bits)
            thr = theta_q[i]
            if adapt is not None:
                thr = thr + ad[i]
            spk = (mem[i] > thr).astype(np.int64)
            mem[i] = mem[i] - spk * thr
            ad[i] = (rho_q * ad[i]) // dmax + inc_q * spk
            prev[i] = spk
            h = spk

        q, scale, bias = int_weights[-1]
        readout = (h.astype(np.float64) @ q.T.astype(np.float64)) * scale[None, :] + bias[None, :]
        readout_q = np.rint(readout * act_scale).astype(np.int64)
        # readout LIF: leaky state, compare, reset by subtraction (spike decoder)
        out_state = (decay_q_out * out_state) // dmax + readout_q
        if cfg.clamp_overflow:
            out_state = _saturate(out_state, cfg.state_bits)
        out_thr = out_theta
        rspk = (out_state > out_thr).astype(np.int64)
        out_state = out_state - rspk * out_thr
        # membrane accumulator: normalised leaky integration of the readout current
        out_mem = (decay_q_mem * out_mem) // dmax + ((dmax - decay_q_mem) * readout_q) // dmax
        # readout spike count; the rate code is the exact mean at the end
        # (accumulating integer means step by step truncates and biases it low)
        spike_sum = spike_sum + rspk

    rate = spike_sum.astype(np.float64) * state_scale / max(t, 1)
    logits = (p["decode"][0] * out_mem + p["decode"][1] * rate) / float(act_scale)
    logits = logits.reshape(-1, slices, int(snn.num_classes)).mean(axis=1)
    return logits.astype(np.float32)


def compare_precisions(
    model,
    spikes: np.ndarray | torch.Tensor,
    labels: np.ndarray | None = None,
    configs: tuple[FixedPointConfig, ...] | None = None,
) -> dict[str, Any]:
    """Accuracy of the float path vs several integer formats."""
    spikes_t = torch.as_tensor(spikes) if not isinstance(spikes, torch.Tensor) else spikes
    model.eval()
    with torch.no_grad():
        ref = model(spikes_t).detach().numpy()
    ref_pred = ref.argmax(1)
    configs = configs or (
        FixedPointConfig(weight_bits=8, state_bits=16, decay_bits=8),
        FixedPointConfig(weight_bits=8, state_bits=8, decay_bits=8),
        FixedPointConfig(weight_bits=4, state_bits=16, decay_bits=8),
        FixedPointConfig(weight_bits=8, state_bits=16, decay_bits=4),
    )
    rows = []
    for cfg in configs:
        q = fixed_point_forward(model, spikes_t, cfg)
        row = {
            **cfg.as_dict(),
            "agreement_with_float": float((q.argmax(1) == ref_pred).mean()),
            "mean_abs_logit_diff": float(np.abs(q - ref).mean()),
            "max_abs_logit_diff": float(np.abs(q - ref).max()),
        }
        if labels is not None:
            row["accuracy"] = float((q.argmax(1) == np.asarray(labels)).mean())
            row["float_accuracy"] = float((ref_pred == np.asarray(labels)).mean())
        rows.append(row)
    return {"float_accuracy": float((ref_pred == labels).mean()) if labels is not None else None,
            "formats": rows}
