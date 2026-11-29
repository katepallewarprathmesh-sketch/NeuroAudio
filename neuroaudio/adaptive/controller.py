"""Adaptive event-budget intelligence.

The shipped network encodes every window with one fixed encoder configuration and
runs a fixed number of simulation steps. Real audio is not like that: long
stretches are quiet or repetitive, and short stretches are the ones that matter.
This package makes the amount of computation depend on what is being heard:

``EventController``      measures local signal change and scales event generation
``BudgetManager``        turns a computation budget into a step count and thresholds
``ConfidenceMonitor``    tracks readout confidence and its stability over windows
``AdaptiveSenseConfig``  the single object that configures all three

Everything is a plain object with ``observe`` / ``decide`` style methods, so the
behaviour is testable without audio files and identical in the CLI, the streaming
path and the dashboard.

Design rules (kept deliberately strict):

* the controller may only change how the *same* trained model is driven — never
  the weights, never the split, never the evaluation protocol;
* every lever it moves is reported, so an accuracy number measured under
  adaptation can be compared against the fixed baseline with the event counts
  that produced it;
* "fewer events" only counts if accuracy is comparable — the benchmarking tools
  report both in the same table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

__all__ = [
    "AdaptiveSenseConfig",
    "EventController",
    "BudgetManager",
    "ConfidenceMonitor",
    "AdaptiveDecision",
]


@dataclass(frozen=True)
class AdaptiveSenseConfig:
    """Policy for adaptive event sensing and budget control.

    Parameters
    ----------
    target_activity:
        Firing / event density the controller steers towards, as a fraction of
        the maximum. Quiet or repetitive audio should end up below it, novel
        audio above it.
    threshold_gain:
        How strongly the encoder threshold moves with measured novelty. A
        higher gain means more aggressive suppression of repetitive input.
    budget_steps:
        ``(min, max)`` number of simulation steps the controller may choose.
        Fewer steps is less computation; more steps is more temporal detail when
        the decision is ambiguous. The default ceiling comes from a measured
        accuracy-vs-budget sweep (``runs/budget_sweep.json``): 85 steps is both
        slightly more accurate and 15 % cheaper than the trained 100-step budget.
    confidence_floor / confidence_ceiling:
        Decisions below the floor earn extra temporal detail; decisions above
        the ceiling let the controller spend less next time.
    smoothing:
        Exponential smoothing of the novelty estimate (1.0 = no smoothing).
    patience:
        Consecutive confident windows required before the budget is reduced.
    """

    target_activity: float = 0.25
    threshold_gain: float = 1.2
    budget_steps: tuple[int, int] = (40, 85)
    confidence_floor: float = 0.35
    confidence_ceiling: float = 0.70
    smoothing: float = 0.35
    patience: int = 1
    gate_novelty: float = 0.02   # novelty below which a confident window is skipped

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_activity": self.target_activity,
            "threshold_gain": self.threshold_gain,
            "budget_steps": list(self.budget_steps),
            "confidence_floor": self.confidence_floor,
            "confidence_ceiling": self.confidence_ceiling,
            "smoothing": self.smoothing,
            "patience": self.patience,
            "gate_novelty": self.gate_novelty,
        }


@dataclass
class AdaptiveDecision:
    """What the controller decided for one window, plus the evidence for it."""

    novelty: float
    activity: float
    threshold_scale: float
    steps: int
    event_budget: int
    reason: Literal["stable", "changing", "ambiguous", "confident", "bootstrap"]
    confidence: float = 0.0
    predicted: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "novelty": round(self.novelty, 4),
            "activity": round(self.activity, 4),
            "threshold_scale": round(self.threshold_scale, 3),
            "steps": self.steps,
            "event_budget": self.event_budget,
            "reason": self.reason,
            "confidence": round(self.confidence, 4),
            "predicted": self.predicted,
        }


def frame_activity(waveform: np.ndarray, frame: int = 512) -> np.ndarray:
    """Short-time RMS of a waveform (the cheapest possible activity sensor)."""
    y = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if y.size < frame:
        return np.array([float(np.sqrt(np.mean(y**2)) if y.size else 0.0)], dtype=np.float32)
    n = y.size // frame
    frames = y[: n * frame].reshape(n, frame)
    return np.sqrt(np.mean(frames**2, axis=1)).astype(np.float32)


class EventController:
    """Adaptive event sensing: change the encoder threshold from local signal change.

    The quantity that matters for a level-crossing encoder is *how much the input
    moves*, not how loud it is: a loud steady tone is cheap to encode (few
    crossings), a quiet but rapidly changing texture is not. So the controller
    measures normalised spectral flux over a running baseline and steers towards a
    target event density: repetitive audio raises the threshold (fewer events),
    changing audio lowers it (more detail where the information is).
    """

    def __init__(self, cfg: AdaptiveSenseConfig | None = None) -> None:
        self.cfg = cfg or AdaptiveSenseConfig()
        self._novelty = None
        self._threshold = 1.0
        self._density: float | None = None
        self._history: list[float] = []

    # ---------------------------------------------------------------- observing
    def novelty(self, features: np.ndarray) -> float:
        """Normalised spectral flux of one ``(bands, frames)`` feature patch.

        Returns a value in roughly ``[0, 1]``: 0 for a perfectly steady signal,
        1 for a patch whose spectrum changes completely from frame to frame.
        """
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] < 2:
            return 0.0
        level = np.abs(x)
        # per-frame energy so loudness does not masquerade as novelty
        energy = level.sum(axis=0, keepdims=True) + 1e-6
        norm = level / energy
        flux = np.abs(np.diff(norm, axis=1)).sum(axis=0)      # (frames-1,)
        raw = float(flux.mean()) if flux.size else 0.0
        # 2.0 is the flux of a spectrum that jumps between disjoint halves
        return float(np.clip(raw / 2.0, 0.0, 1.0))

    def observe(self, features: np.ndarray) -> float:
        """Update the controller from one feature patch; returns the novelty estimate."""
        value = self.novelty(features)
        if self._novelty is None:
            self._novelty = value
        else:
            a = float(np.clip(self.cfg.smoothing, 0.0, 1.0))
            self._novelty = a * value + (1.0 - a) * self._novelty
        self._history.append(value)

        # The threshold is steered by *how many events the encoder would emit*, not
        # by novelty: novelty says whether the input changed, density says what it
        # costs. A steady input is cheap to encode in change channels and expensive
        # in level channels; only the measured density knows which dominates, so the
        # controller steers on a cheap proxy of the level channels and corrects it
        # with the realised event count when the caller reports one.
        # proxy density: how much of the time-frequency surface is above the
        # window's own noise floor (a quiet window is mostly floor, a busy one is not)
        x = np.asarray(features, dtype=np.float32)
        level = np.abs(x)
        floor = float(np.percentile(level, 20)) if level.size else 0.0
        span = float(np.percentile(level, 90)) - floor
        proxy = float(np.mean(level > floor + 0.5 * span)) if span > 1e-6 else 0.0
        self._density = proxy if self._density is None else 0.7 * self._density + 0.3 * proxy
        ratio = self._density / max(self.cfg.target_activity, 1e-6)
        scale = 1.0 + self.cfg.threshold_gain * (np.log(max(ratio, 1e-6)) / np.log(4.0))
        self._threshold = float(np.clip(scale, 0.5, 4.0))
        return self._novelty

    def report_density(self, measured: float) -> None:
        """Feed back the realised event density so the scale self-corrects."""
        if measured is None or not np.isfinite(measured):
            return
        self._density = 0.5 * float(measured) + 0.5 * (self._density if self._density is not None else measured)

    def should_process(self, confidence: float | None = None,
                       last_label: str | None = None,
                       reference: float | None = None) -> tuple[bool, str]:
        """Decide whether this window deserves computation at all.

        A level-crossing front-end measures *change*, not loudness, so a steady
        input is already cheap to encode but still costs a full network pass.
        The gate removes that pass: when the signal has not moved and the previous
        decision was confident, the previous decision is carried forward and the
        window costs zero synaptic events.

        Returns ``(process, why)``.
        """
        if confidence is None or last_label is None:
            return True, "bootstrap"
        if self._novelty is None:
            return True, "bootstrap"
        if self._novelty > self.cfg.gate_novelty:
            return True, "changing"
        # "confident" means at least as confident as this model usually is; an
        # absolute threshold would never fire on a well-calibrated-but-uncertain
        # 50-class network
        floor = reference if reference and reference > 0 else self.cfg.confidence_ceiling
        if confidence < floor:
            return True, "unsure"
        return False, "steady"

    @property
    def threshold_scale(self) -> float:
        return self._threshold

    @property
    def novelty_estimate(self) -> float:
        return float(self._novelty or 0.0)

    def reason(self) -> Literal["stable", "changing", "bootstrap"]:
        if not self._history:
            return "bootstrap"
        return "changing" if self._novelty and self._novelty > self.cfg.target_activity else "stable"

    @property
    def density(self) -> float:
        return float(self._density or 0.0)

    def reset(self) -> None:
        self._novelty = None
        self._threshold = 1.0
        self._density = None
        self._history.clear()


class BudgetManager:
    """Turn a computation budget into a number of simulation steps.

    ``min`` steps is the floor (cheapest decision), ``max`` is the ceiling used
    when confidence is low. The controller never exceeds the ceiling, so a
    deployment can size its time budget from ``max`` alone.
    """

    def __init__(self, cfg: AdaptiveSenseConfig | None = None) -> None:
        self.cfg = cfg or AdaptiveSenseConfig()
        lo, hi = self.cfg.budget_steps
        if not 1 <= lo <= hi:
            raise ValueError("budget_steps must be a (min, max) pair with 1 <= min <= max")
        self.steps = hi
        self._confident_run = 0
        self.spent: list[int] = []

    def plan(self, novelty: float, confidence: float | None = None) -> int:
        lo, hi = self.cfg.budget_steps
        if confidence is None:
            # bootstrap: no evidence yet, start in the middle of the budget
            self.steps = int(round((lo + hi) / 2))
            self.spent.append(self.steps)
            return self.steps
        if confidence < self.cfg.confidence_floor:
            # ambiguous: buy temporal detail
            target = hi
            self._confident_run = 0
        elif confidence > self.cfg.confidence_ceiling:
            self._confident_run += 1
            target = lo if self._confident_run >= max(self.cfg.patience, 1) else lo + (hi - lo) // 2
        else:
            self._confident_run = 0
            target = lo + (hi - lo) // 2
        # novel audio earns detail even when the classifier is confident
        if novelty > self.cfg.target_activity:
            target = int(round(target + (hi - target) * min(novelty, 1.0)))
        self.steps = int(np.clip(target, lo, hi))
        self.spent.append(self.steps)
        return self.steps

    @property
    def mean_steps(self) -> float:
        return float(np.mean(self.spent)) if self.spent else float(self.cfg.budget_steps[1])

    @property
    def saved_fraction(self) -> float:
        hi = self.cfg.budget_steps[1]
        return float(1.0 - self.mean_steps / hi)

    def reset(self) -> None:
        self.steps = self.cfg.budget_steps[1]
        self._confident_run = 0
        self.spent.clear()


class ConfidenceMonitor:
    """Track decision confidence and its stability across windows.

    Two numbers matter: the confidence of the current decision, and whether it
    agrees with recent decisions. A confident but flickering decision is not
    evidence of a stable input, so the controller treats it as ambiguous.
    """

    def __init__(self, window: int = 5) -> None:
        self.window = int(window)
        self.confidences: list[float] = []
        self.labels: list[int] = []
        # a 50-class model is globally under-confident, so "confident enough" has to
        # be judged against this model's own typical confidence, not an absolute
        # number picked before deployment
        self.reference: float = 0.0
        self._seen: list[float] = []

    def update(self, probabilities: np.ndarray, predicted: int) -> float:
        p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        current = float(p[predicted])
        self.confidences.append(current)
        self.labels.append(int(predicted))
        self._seen.append(current)
        if len(self._seen) > 200:
            self._seen.pop(0)
        self.reference = float(np.median(self._seen)) if self._seen else 0.0
        if len(self.confidences) > self.window:
            self.confidences.pop(0)
            self.labels.pop(0)
        return self.confidence

    @property
    def confidence(self) -> float:
        if not self.confidences:
            return 0.0
        base = float(np.mean(self.confidences))
        if len(self.labels) < 2:
            return base
        agreement = float(np.mean(np.asarray(self.labels) == self.labels[-1]))
        return float(base * (0.5 + 0.5 * agreement))

    @property
    def stable(self) -> bool:
        return len(self.labels) < 2 or len(set(self.labels[-3:])) == 1

    def reset(self) -> None:
        self.confidences.clear()
        self.labels.clear()
        self._seen.clear()
        self.reference = 0.0


def calibrate_from_sweeps(budget_sweep: str | dict, density_sweep: str | dict,
                          tolerance: float = 0.01) -> AdaptiveSenseConfig:
    """Pick the operating point from measured sweeps instead of a guess.

    Both sweeps are produced by the project's own tools
    (``tools/budget_sweep.py``, ``tools/density_sweep.py``) on the held-out fold. The
    rule is the product's stated criterion: **the cheapest configuration whose
    accuracy is within ``tolerance`` of the best one measured**. The result becomes
    the controller's budget range and target density.

        cfg = calibrate_from_sweeps("runs/budget_sweep.json", "runs/density_sweep.json")
        pipeline = AdaptivePipeline(clf, cfg)

    A sweep that is missing or empty raises, because a silently guessed operating
    point is exactly what this function exists to prevent.
    """
    import json
    from pathlib import Path

    def _load(source) -> dict:
        if isinstance(source, dict):
            return source
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"calibration sweep not found: {path}")
        return json.loads(path.read_text())

    steps = _load(budget_sweep).get("sweep") or []
    density = _load(density_sweep).get("sweep") or []
    if not steps or not density:
        raise ValueError("calibration sweeps are empty; run the sweep tools first")

    best_steps = max(r["accuracy"] for r in steps)
    cheap_step = min((r for r in steps if r["accuracy"] >= best_steps - tolerance),
                     key=lambda r: r["synaptic_events_per_clip"])
    best_density = max(r["accuracy"] for r in density)
    cheap_density = min((r for r in density if r["accuracy"] >= best_density - tolerance),
                        key=lambda r: r["input_spikes_per_clip"])

    lo = max(4, int(round(0.5 * cheap_step["steps"])))
    cfg = AdaptiveSenseConfig(
        budget_steps=(lo, int(cheap_step["steps"])),
        target_activity=float(cheap_density["density_scale"]) * 0.25,
    )
    return cfg
