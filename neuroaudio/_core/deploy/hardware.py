"""Hardware-aware accounting: sparse compute, memory, latency and energy.

Three distinct kinds of number live here, and they are never mixed:

``measured``   wall-clock latency and spike activity of this implementation
``simulated``  integer datapath results (weights x states x decay precision)
``estimated``  analytical memory and energy derived from the above, with the
               assumption attached to every single figure

Energy is an *estimate* with declared per-operation costs. It is useful for
comparing two spiking models on the same assumptions and useless as a claim
about silicon, hence ``"energy_is_estimate": True`` in every document this
module produces.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

__all__ = [
    "EnergyModel",
    "SparseConnectivity",
    "memory_report",
    "synop_report",
    "latency_report",
    "energy_report",
    "hardware_document",
]


@dataclass(frozen=True)
class EnergyModel:
    """Per-operation costs in picojoules (declared, not measured).

    Defaults follow the published 45 nm CMOS synapse/neuron figures used
    throughout the neuromorphic literature (32-bit float MAC vs 32-bit integer
    AC vs synaptic event). Change them to match a target process and the report
    changes with them.
    """

    mac_pj: float = 4.6          # 32-bit floating-point multiply-accumulate
    ac_pj: float = 0.9           # 32-bit integer accumulate (synaptic event)
    neuron_update_pj: float = 0.5  # membrane update (leak, compare, reset)
    memory_pj_per_bit: float = 0.0  # off by default: DRAM/SRAM costs are design specific

    def as_dict(self) -> dict[str, float]:
        return {
            "mac_pj": self.mac_pj,
            "ac_pj": self.ac_pj,
            "neuron_update_pj": self.neuron_update_pj,
            "memory_pj_per_bit": self.memory_pj_per_bit,
            "source": "declared per-operation costs (45 nm CMOS literature figures)",
        }


@dataclass
class SparseConnectivity:
    """Pruning mask for the hidden weight matrices."""

    density: float = 1.0
    mask: list[np.ndarray] = field(default_factory=list)

    @classmethod
    def random(cls, shapes: list[tuple[int, int]], density: float, seed: int = 0) -> "SparseConnectivity":
        rng = np.random.default_rng(seed)
        mask = [rng.random(shape) < density for shape in shapes]
        return cls(density=density, mask=mask)

    def apply(self, weights: list[np.ndarray]) -> list[np.ndarray]:
        if not self.mask:
            return weights
        return [w * m for w, m in zip(weights, self.mask)]


def _layers(model) -> list[torch.nn.Linear]:
    return [m for m in model.modules() if isinstance(m, torch.nn.Linear)]


def memory_report(model, state_bits: int = 16, weight_bits: int = 8) -> dict[str, Any]:
    """Parameter memory, state memory and buffer sizes for one inference."""
    linears = _layers(model)
    params = sum(p.numel() for p in model.parameters())
    # Every spiking layer holds a membrane potential, the readout included: its
    # logits are read from a pooled current over the last steps, so its membrane
    # has to live somewhere too. Charging only the hidden layers understates the
    # state by the readout width and disagrees with the per-layer rows below.
    spiking = [l.out_features for l in linears]
    hidden = spiking[:-1]
    per_layer = []
    for i, layer in enumerate(linears):
        per_layer.append({
            "name": "readout" if i == len(linears) - 1 else f"hidden{i + 1}",
            "shape": [layer.out_features, layer.in_features],
            "weights": int(layer.weight.numel()),
            "bias": int(layer.bias.numel()) if layer.bias is not None else 0,
            "weight_bytes_int": round(layer.weight.numel() * weight_bits / 8, 1),
            "state_bytes": round(layer.out_features * state_bits / 8, 1),
        })
    adaptive = getattr(model.cfg, "neuron", "lif") == "adaptive"
    return {
        "parameters": int(params),
        "weight_bytes": {
            "int": round(params * weight_bits / 8, 1),
            "float32": round(params * 4, 1),
        },
        "state_bytes_per_inference": {
            # membrane + adaptation cover every spiking layer, readout included
            "membrane": round(sum(spiking) * state_bits / 8, 1),
            "adaptation": round(sum(spiking) * state_bits / 8, 1) if adaptive else 0.0,
            "spike_flags": round(sum(spiking) / 8, 1),
            "total": round(sum(spiking) * state_bits / 8 * (2 if adaptive else 1)
                           + sum(spiking) / 8, 1),
        },
        "layers": per_layer,
        "note": ("state is per sample and includes the readout membrane; batch "
                 "inference multiplies membrane/adaptation bytes"),
    }


def synop_report(model, activity: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dense worst-case and event-driven synaptic operations per inference.

    ``activity`` may carry ``spikes_per_sample`` (mean hidden spikes) and
    ``steps``; without it only the dense bound is reported, because an
    event-driven number without measured activity is a guess.
    """
    linears = _layers(model)
    steps = int((activity or {}).get("timesteps") or getattr(model.cfg, "steps", 100) or 100)
    dense_synapses = sum(l.in_features * l.out_features for l in linears) * steps
    updates = sum(l.out_features for l in linears[:-1]) * steps
    doc: dict[str, Any] = {
        "timesteps": steps,
        "dense_synaptic_operations": int(dense_synapses),
        "dense_macs_equivalent": int(2 * dense_synapses),
        "neuron_updates": int(updates),
        "per_layer": [
            {"name": "readout" if i == len(linears) - 1 else f"hidden{i + 1}",
             "synapses": l.in_features * l.out_features,
             "dense_operations": l.in_features * l.out_features * steps}
            for i, l in enumerate(linears)
        ],
    }
    spikes = (activity or {}).get("spikes_per_sample")
    if spikes is not None:
        rate = float(spikes) / max(updates, 1)
        doc["measured_hidden_spikes_per_sample"] = float(spikes)
        doc["firing_rate"] = round(min(max(rate, 0.0), 1.0), 4)
        doc["event_driven_synaptic_operations"] = int(round(dense_synapses * min(max(rate, 0.0), 1.0)))
        doc["savings_vs_dense"] = round(1.0 - min(max(rate, 0.0), 1.0), 3)
    return doc


def latency_report(model, spikes: torch.Tensor, repeats: int = 20, warmup: int = 2) -> dict[str, Any]:
    """Measured wall-clock latency and throughput of the host implementation."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(spikes)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(spikes)
            times.append((time.perf_counter() - t0) * 1000)
    times_np = np.array(times)
    per_sample = times_np.mean() / max(len(spikes), 1)
    return {
        "batch": int(len(spikes)),
        "repeats": repeats,
        "mean_ms_per_batch": round(float(times_np.mean()), 3),
        "mean_ms_per_sample": round(float(per_sample), 3),
        "p95_ms_per_batch": round(float(np.percentile(times_np, 95)), 3),
        "throughput_samples_per_s": round(1000.0 / per_sample, 1) if per_sample > 0 else None,
        "kind": "measured",
    }


def energy_report(synops: dict[str, Any], energy: EnergyModel | None = None) -> dict[str, Any]:
    """Analytical energy from operation counts, dense and event-driven."""
    e = energy or EnergyModel()
    dense = synops["dense_synaptic_operations"]
    updates = synops.get("neuron_updates", 0)
    event = synops.get("event_driven_synaptic_operations", dense)
    dense_pj = dense * e.ac_pj + updates * e.neuron_update_pj
    event_pj = event * e.ac_pj + updates * e.neuron_update_pj
    mac_pj = synops.get("dense_macs_equivalent", 2 * dense) * e.mac_pj
    to_mj = 1e-9  # pJ -> mJ
    return {
        "energy_is_estimate": True,
        "model": e.as_dict(),
        "dense_event_pj": round(dense_pj, 1),
        "dense_event_mj": round(dense_pj * to_mj, 6),
        "event_driven_pj": round(event_pj, 1),
        "event_driven_mj": round(event_pj * to_mj, 6),
        "float_mac_equivalent_pj": round(mac_pj, 1),
        "savings_vs_dense_event": round(1.0 - event_pj / max(dense_pj, 1e-9), 3),
        "savings_vs_float_macs": round(1.0 - event_pj / max(mac_pj, 1e-9), 3),
        "note": "analytical estimate from operation counts and declared per-op costs; not a silicon measurement",
    }


def _preset(weight_bits: int, state_bits: int, decay_bits: int, headroom: float):
    from .fixedpoint import FixedPointConfig

    return FixedPointConfig(weight_bits=weight_bits, state_bits=state_bits,
                            decay_bits=decay_bits, headroom=headroom)


def hardware_document(
    model,
    spikes: torch.Tensor,
    activity: dict[str, Any] | None = None,
    labels: np.ndarray | None = None,
    state_bits: int = 16,
    weight_bits: int = 8,
    repeats: int = 20,
    headroom: float = 0.0,
) -> dict[str, Any]:
    """Full hardware-oriented report for one model and one spike batch.

    ``headroom <= 0`` (the default) measures the membrane dynamic range the
    trained network actually uses and sizes the fixed-point state from it, so a
    reported "int8 accuracy" is the accuracy of a format that can hold the state,
    not of a format chosen before looking.
    """
    from .fixedpoint import compare_precisions, membrane_range

    act = dict(activity or {})
    act.setdefault("timesteps", int(spikes.shape[1]))
    required = membrane_range(model, spikes)
    headroom = float(headroom) if headroom and headroom > 0 else round(required * 1.05, 2)
    synops = synop_report(model, act)
    doc = {
        "memory": memory_report(model, state_bits=state_bits, weight_bits=weight_bits),
        "compute": synops,
        "latency": latency_report(model, spikes, repeats=repeats),
        "energy": energy_report(synops),
        "quantization": compare_precisions(
            model, spikes, labels=labels,
            configs=(
                _preset(weight_bits, state_bits, 16, headroom),
                _preset(weight_bits, 24, 16, headroom),
                _preset(weight_bits, 32, 16, headroom),
                _preset(max(weight_bits - 4, 4), state_bits, 16, headroom),
            ),
        ),
        "quantization_preset": {
            "weight_bits": weight_bits,
            "state_bits": state_bits,
            "headroom": headroom,
            "required_headroom": round(required, 2),
            "note": "state range as a multiple of the firing threshold, measured "
                    "from the trained network; too little headroom saturates the "
                    "membrane, and a small decay fraction loses the leak",
        },
    }
    doc["measured"] = ["latency", "spike activity"]
    doc["simulated"] = ["fixed-point / integer-weight accuracy"]
    doc["estimated"] = ["memory", "synaptic operations", "energy"]
    return doc
