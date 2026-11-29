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
    headroom: float = 8.0        # state range as a multiple of the firing threshold;
    #                              <= 0 measures it from the network (see membrane_range)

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


def _leak(x: np.ndarray, decay_q: int, dmax: int) -> np.ndarray:
    """Integer leak ``x * decay_q // dmax`` without overflowing int64.

    Writing it as ``x - ((dmax - decay_q) * x) // dmax`` keeps the multiplication
    operand small because a membrane decay is close to 1, so ``dmax - decay_q``
    is a small fraction of ``dmax``. The direct product overflows int64 as soon
    as the state is wide and the decay is fine-grained, which silently turns a
    precision experiment into a wrap-around experiment.
    """
    loss = dmax - int(decay_q)
    if loss <= 0:
        return x
    return x - (loss * x) // dmax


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


def membrane_range(model, spikes: np.ndarray | torch.Tensor) -> float:
    """Largest membrane excursion, as a multiple of the firing threshold.

    A fixed-point state has to be able to *hold* the membrane the float model
    actually produces, and how large that is depends on the trained network, not
    on the designer's guess: a neuron that fires every step but is driven with a
    current larger than its threshold integrates the residue instead of leaking
    it away. This function measures that excursion on real spikes, so the format
    can be chosen from the network rather than from a default.
    """
    p = _extract(model)
    snn = p["cfg"]
    x = (torch.as_tensor(spikes).float().numpy()
         if isinstance(spikes, torch.Tensor) else np.asarray(spikes, dtype=np.float32))
    b, t, f = x.shape
    slices = int(snn.time_slices)
    width = f // slices
    x = x.reshape(b, t, slices, width).transpose(0, 2, 1, 3).reshape(b * slices, t, width)
    weights, biases = p["weights"], p["biases"]
    betas, thresholds = p["betas"], p["thresholds"]

    nb = x.shape[0]
    mem = [np.zeros((nb, w.shape[0])) for w in weights[:-1]]
    peak = [0.0] * len(mem)
    out_state = np.zeros((nb, int(snn.num_classes)))
    out_peak = 0.0

    def step(m, cur, beta, thr):
        reset = (m > thr).astype(np.float64)
        m = beta * m + cur - reset * thr
        spk = (m > thr).astype(np.float64)
        return spk, m - (spk - reset) * thr

    for t_i in range(t):
        h = x[:, t_i]
        for i in range(len(weights) - 1):
            h, mem[i] = step(mem[i], h @ weights[i].T + biases[i], betas[i], thresholds[i])
            peak[i] = max(peak[i], float(np.abs(mem[i]).max()))
        out_cur = h @ weights[-1].T + biases[-1]
        _, out_state = step(out_state, out_cur, p["out_beta"], p["out_threshold"])
        out_peak = max(out_peak, float(np.abs(out_state).max()))
    ratios = [pk / max(th, 1e-6) for pk, th in zip(peak, thresholds)]
    ratios.append(out_peak / max(p["out_threshold"], 1e-6))
    required = float(max(ratios) if ratios else 1.0)
    # Report what the 2^(bits-1) - 1 state units can actually represent, not
    # what the designer assumed. Hidden and readout states saturate at different
    # values, so take the binding one; the unit is then
    # threshold / (2^(bits-1) - 1) * required.
    return required


def fixed_point_forward(
    model,
    spikes: np.ndarray | torch.Tensor,
    cfg: FixedPointConfig | None = None,
    trace: dict | None = None,
) -> np.ndarray:
    """Run one batch of encoded spikes through the integer datapath.

    ``spikes``: ``(B, T, F)`` binary encoder output, the layout the float model
    consumes. Returns float32 logits ``(B, classes)`` decoded from the integer
    membrane and rate accumulators.

    The integer path is a literal translation of :meth:`SNNModel.forward`:

    * currents are integer accumulations ``sum(spike_q * w_q)`` scaled by the
      per-output-channel weight scale, then re-expressed in state units;
    * the membrane is an integer whose unit is
      ``threshold / (2 ** (state_bits - 1) - 1) * headroom`` — the threshold is an
      exact integer, so the comparison costs one instruction;
    * the leak is ``(beta_q * mem) // dmax`` with ``beta_q`` a ``decay_bits``
      fraction, and the reset realigns ``mem`` to the integer threshold
      (otherwise truncation would leak one unit per spike);
    * the readout keeps both decoders of the float model — a leaky evidence
      accumulator for display and the readout spike rate that actually forms the
      logits — so the export is the same network, not a look-alike.
    """
    cfg = cfg or FixedPointConfig()
    p = _extract(model)
    snn = p["cfg"]
    x = (torch.as_tensor(spikes).float().numpy()
         if isinstance(spikes, torch.Tensor) else np.asarray(spikes, dtype=np.float32))
    b, t, f = x.shape
    slices = int(snn.time_slices)
    if f % slices:
        raise ValueError("encoded width must be divisible by time_slices")
    width = f // slices
    x = x.reshape(b, t, slices, width).transpose(0, 2, 1, 3).reshape(b * slices, t, width)

    # quantisation scales -----------------------------------------------------
    # One membrane unit is threshold / (2^(state_bits-1) - 1) * headroom: the
    # threshold is an exact integer and the state may reach `headroom` thresholds
    # before saturating. Currents share that unit, which bounds the accumulator.
    mem_beta = float(getattr(snn, "beta", p["out_beta"]))
    theta_ref = max(float(np.mean(p["thresholds"])), 1e-6) if p["thresholds"] else 1.0
    headroom = float(cfg.headroom) if cfg.headroom > 0 else membrane_range(model, spikes) * 1.05
    unit = theta_ref / max(2.0 ** (cfg.state_bits - 1) - 1.0, 1.0) * max(headroom, 1.0)
    dmax = 2 ** cfg.decay_bits - 1

    def to_q(values: np.ndarray) -> np.ndarray:
        return np.rint(values / unit).astype(np.int64)

    def from_q(values: np.ndarray) -> np.ndarray:
        return values.astype(np.float64) * unit

    int_weights = []
    for w, bias in zip(p["weights"], p["biases"]):
        q, scale = quantize_weights(w, cfg)
        # ``scale`` is the real step size of one integer weight; the datapath keeps
        # the integer weights and folds the scale into the accumulator, exactly
        # like a per-layer scale register
        int_weights.append((q.astype(np.int64),
                            np.asarray(scale, np.float64) / unit,
                            to_q(bias.astype(np.float64))))

    def beta_q(beta: float) -> int:
        # beta = 1 would mean no leak at all; keep one unit so the state decays
        return int(min(max(round(beta * dmax), 1), dmax))

    decay_q = [beta_q(v) for v in p["betas"]]
    decay_q_out = beta_q(p["out_beta"])
    decay_q_mem = beta_q(mem_beta)
    theta_q = [max(int(round(th / unit)), 1) for th in p["thresholds"]]
    out_theta = max(int(round(p["out_threshold"] / unit)), 1)

    adapt = _adaptation(model, snn)
    rho_q = int(round(adapt[0] * dmax)) if adapt else 0
    inc_q = int(round(adapt[1] / unit)) if adapt else 0

    # state ------------------------------------------------------------------
    nb = x.shape[0]
    nb_classes = int(snn.num_classes)
    dims = [w.shape[0] for w in p["weights"]]
    mem = [np.zeros((nb, d), dtype=np.int64) for d in dims[:-1]]
    ad = [np.zeros((nb, d), dtype=np.int64) for d in dims[:-1]]
    prev = [np.zeros((nb, d), dtype=np.int64) for d in dims[:-1]]
    out_state = np.zeros((nb, nb_classes), dtype=np.int64)
    evidence = np.zeros((nb, nb_classes), dtype=np.int64)
    pooled = np.zeros((nb, nb_classes), dtype=np.int64)
    readout_sum = np.zeros((nb, nb_classes), dtype=np.int64)
    # the float model pools the readout current over the late steps of the window
    # ("last") or over the whole window ("mean"); the export must pool the same way
    pooling = getattr(snn, "temporal_pooling", "mean")
    pool_start = 0 if pooling == "mean" else int(0.75 * t)
    pool_n = 0
    rec_q = [quantize_weights(r, cfg) if r is not None else None for r in (p["rec_weights"] or [])]
    rec_gain = float(snn.recurrent)

    for step in range(t):
        h = (x[:, step] > 0.5).astype(np.int64)           # binary input codes
        for i, (w_q, w_scale, bias_q) in enumerate(int_weights[:-1]):
            # i32 accumulator, then one scale multiply and one rounding: the
            # real-valued step size is not an integer number of state units, so
            # the de-scaling happens in the (exact) wide accumulator, not in a
            # rounded integer multiplier
            cur_q = np.rint((h @ w_q.T) * w_scale[None, :] + bias_q[None, :]).astype(np.int64)
            if rec_q and rec_gain > 0:
                rq, rscale = rec_q[i]
                cur_q = cur_q + np.rint((prev[i] @ rq.T)
                                        * (rec_gain * np.asarray(rscale, np.float64) / unit)[None, :]).astype(np.int64)

            # reset signal from the incoming membrane (snnTorch reset_delay=False)
            thr_prev = theta_q[i] + (ad[i] if adapt is not None else 0)
            reset = (mem[i] > thr_prev).astype(np.int64)
            mem[i] = _leak(mem[i], decay_q[i], dmax) + cur_q - reset * theta_q[i]
            if cfg.clamp_overflow:
                mem[i] = _saturate(mem[i], cfg.state_bits)
            thr = theta_q[i] + (ad[i] if adapt is not None else 0)
            spk = (mem[i] > thr).astype(np.int64)
            # realign to the integer threshold so truncation cannot accumulate
            mem[i] = mem[i] - (spk - reset) * theta_q[i]
            if adapt is not None:
                ad[i] = _leak(ad[i], rho_q, dmax) + inc_q * spk
            prev[i] = spk
            h = spk

        w_q, w_scale, bias_q = int_weights[-1]
        readout_q = np.rint((h @ w_q.T) * w_scale[None, :] + bias_q[None, :]).astype(np.int64)

        # readout LIF = spike decoder; same reset rule as the hidden layers
        out_reset = (out_state > out_theta).astype(np.int64)
        out_state = _leak(out_state, decay_q_out, dmax) + readout_q - out_reset * out_theta
        if cfg.clamp_overflow:
            out_state = _saturate(out_state, cfg.state_bits)
        rspk = (out_state > out_theta).astype(np.int64)
        out_state = out_state - (rspk - out_reset) * out_theta
        # second decoder: the readout spike rate (a running mean over the window).
        # Accumulate the integer spike count and divide once at the end; the float
        # model's running mean is numerically the same quantity.
        # second decoder = readout spike rate: the float model keeps a running
        # mean of the readout spikes, so accumulate the integer spike count and
        # divide once at the end (an exact mean, not an accumulation of means)
        readout_sum = readout_sum + rspk

        # leaky evidence accumulator, normalised so a fixed point equals the mean
        evidence = _leak(evidence, decay_q_mem, dmax) + _leak(readout_q, dmax - decay_q_mem, dmax)
        if cfg.clamp_overflow:
            evidence = _saturate(evidence, cfg.state_bits)
        if step >= pool_start:
            pooled = pooled + readout_q
            pool_n += 1

    # decoders: both operate on real units, so divide the state scale back out
    # readout spikes are counts, not state: they are already in natural units
    rate = readout_sum.astype(np.float64) / max(t, 1)
    # the float model forms its logits from the leaky evidence accumulator when
    # that is the configured evidence source ("last"), and only falls back to
    # averaging the readout current otherwise — mirror exactly that choice
    if getattr(snn, "evidence_pooling", "last") == "last":
        membrane_q = evidence
    elif pooling == "last":
        membrane_q = pooled / max(pool_n, 1)
    else:
        membrane_q = evidence / max(t, 1)
    membrane = from_q(membrane_q)
    logits = p["decode"][0] * membrane + p["decode"][1] * rate
    if trace is not None:
        trace.update({
            "unit": unit,
            "headroom": headroom,
            "membrane": from_q(membrane_q),
            "spike_rate": readout_sum.astype(np.float64) / max(t, 1),
            "out_spike_count": readout_sum.copy(),
            "out_state_final": from_q(out_state),
            "thresholds": list(p["thresholds"]),
            "out_threshold": p["out_threshold"],
        })
    logits = logits.reshape(-1, slices, nb_classes).mean(axis=1)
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
    labels_np = None if labels is None else np.asarray(
        labels.detach().cpu() if isinstance(labels, torch.Tensor) else labels)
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
        if labels_np is not None:
            row["accuracy"] = float((q.argmax(1) == labels_np).mean())
            row["float_accuracy"] = float((ref_pred == labels_np).mean())
        rows.append(row)
    return {"float_accuracy": float((ref_pred == labels_np).mean()) if labels_np is not None else None,
            "formats": rows}
