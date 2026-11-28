"""Training-time sparsity shaping: few spikes, same answers.

Reporting sparsity is easy; *controlling* it is what makes a spiking model
deployable. This module adds a differentiable sparsity regulariser over the
hidden-layer spike counts and a target-firing-rate controller, both of which
trade a little accuracy for a lot of silence.

Use it as::

    from neuroaudio._core.models.sparsity import SparsityConfig, spike_penalty

    out = model(spikes)                      # SNNOutput with spike_counts
    loss = criterion(out.logits, y) + spike_penalty(out, cfg)

The penalty is the normalised L1 activity of the hidden layers, i.e. the exact
quantity an event-driven accelerator pays for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["SparsityConfig", "spike_penalty", "activity_report", "SparsityController"]


@dataclass(frozen=True)
class SparsityConfig:
    """Regularisation strength and the operating point to aim for."""

    penalty: float = 0.0          # weight of the L1 activity term
    target_rate: float = 0.05     # desired hidden firing rate (spikes/neuron/step)
    tolerance: float = 0.02       # band around target_rate that is "free"

    def as_dict(self) -> dict[str, Any]:
        return {
            "penalty": self.penalty,
            "target_rate": self.target_rate,
            "tolerance": self.tolerance,
        }


def spike_penalty(output, cfg: SparsityConfig) -> torch.Tensor:
    """L1 activity penalty over hidden-layer spikes (zero when ``penalty == 0``).

    ``output`` is an ``SNNOutput``; when spike counts were not materialised the
    penalty is zero, so the same training loop works with and without it.
    """
    if cfg.penalty <= 0 or getattr(output, "spike_counts", None) is None:
        # fall back to the scalar counters when full traces were not kept
        if cfg.penalty <= 0:
            return torch.zeros((), dtype=torch.float32)
        total = float(getattr(output, "total_spikes", 0.0))
        updates = max(int(getattr(output, "neuron_updates", 1)), 1)
        return torch.tensor(cfg.penalty * total / updates, dtype=torch.float32)
    spikes = output.spike_counts
    return cfg.penalty * spikes.abs().mean()


def activity_report(output) -> dict[str, float]:
    """Firing-rate summary that a hardware budget can be derived from."""
    updates = max(int(getattr(output, "neuron_updates", 1)), 1)
    total = float(getattr(output, "total_spikes", 0.0))
    layer = list(getattr(output, "layer_spikes", []) or [])
    report = {
        "spikes": total,
        "neuron_updates": int(getattr(output, "neuron_updates", 0)),
        "firing_rate": total / updates,
        "readout_spikes": float(getattr(output, "readout_spikes", 0.0)),
    }
    for i, spikes in enumerate(layer):
        report[f"layer{i}_spikes"] = float(spikes)
    return report


class SparsityController:
    """Nudge the penalty weight until the hidden firing rate hits ``target_rate``.

    A simple bang-bang controller is enough: if the measured rate is above the
    tolerance band the penalty is increased, below it the penalty is relaxed.
    The controller is deterministic and stateless across processes, so runs stay
    reproducible.
    """

    def __init__(self, target_rate: float = 0.05, penalty: float = 1e-3,
                 step: float = 1.4, max_penalty: float = 10.0,
                 tolerance: float = 0.02) -> None:
        self.target_rate = float(target_rate)
        self.penalty = float(penalty)
        self.step = float(step)
        self.max_penalty = float(max_penalty)
        self.tolerance = float(tolerance)
        self.history: list[dict[str, float]] = []

    def observe(self, firing_rate: float) -> float:
        """Record a measured rate and return the updated penalty."""
        if firing_rate > self.target_rate + self.tolerance:
            self.penalty = min(self.penalty * self.step, self.max_penalty)
        elif firing_rate < self.target_rate - self.tolerance:
            self.penalty = max(self.penalty / self.step, 1e-6)
        self.history.append({"firing_rate": float(firing_rate), "penalty": self.penalty})
        return self.penalty

    def config(self) -> SparsityConfig:
        return SparsityConfig(penalty=self.penalty, target_rate=self.target_rate,
                              tolerance=self.tolerance)
