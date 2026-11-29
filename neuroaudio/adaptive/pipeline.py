"""Adaptive inference: the same trained network, driven by a budget controller.

``AdaptivePipeline`` wraps a loaded :class:`~neuroaudio.api.AudioClassifier` and
changes *only how the network is driven*:

1. measure the novelty of the incoming features (``EventController``);
2. scale the encoder threshold and regenerate the spikes for this window;
3. choose a simulation-step budget from novelty and the previous confidence
   (``BudgetManager``);
4. run the network for exactly that many steps and decode the class evidence;
5. update the confidence monitor, which feeds the next step-3 decision.

Nothing here touches the weights, the split or the evaluation protocol, so an
accuracy measured under adaptation is comparable with the fixed baseline — and the
number of synaptic events that produced it is reported alongside.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .controller import (
    AdaptiveDecision,
    AdaptiveSenseConfig,
    BudgetManager,
    ConfidenceMonitor,
    EventController,
)

if TYPE_CHECKING:  # pragma: no cover
    from ..api import AudioClassifier

__all__ = ["AdaptiveWindow", "AdaptivePipeline"]


@dataclass
class AdaptiveWindow:
    """One adaptive decision, with everything needed to explain it."""

    label: str
    confidence: float
    probabilities: np.ndarray
    decision: AdaptiveDecision
    spikes: int
    synaptic_events: int
    dense_synapses: int
    latency_ms: float
    gated: bool = False
    gate_reason: str | None = None
    fixed_case: dict[str, Any] = field(default_factory=dict)

    @property
    def savings_vs_dense(self) -> float:
        if self.dense_synapses <= 0:
            return 0.0
        return 1.0 - self.synaptic_events / self.dense_synapses

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "decision": self.decision.as_dict(),
            "spikes": int(self.spikes),
            "synaptic_events": int(self.synaptic_events),
            "dense_synapses": int(self.dense_synapses),
            "savings_vs_dense": round(self.savings_vs_dense, 4),
            "latency_ms": round(float(self.latency_ms), 3),
            "gated": self.gated,
            "gate_reason": self.gate_reason,
            "fixed_case": self.fixed_case,
        }


def _synapses(model) -> int:
    """Synapses of the dense forward pass, per sample per step."""
    total = 0
    for fc in getattr(model, "fc", []):
        total += int(fc.in_features) * int(fc.out_features)
    return total


class AdaptivePipeline:
    """Drive a trained classifier with adaptive event sensing and budget control."""

    def __init__(
        self,
        clf: "AudioClassifier",
        cfg: AdaptiveSenseConfig | None = None,
        *,
        adaptive_encoding: bool = True,
        adaptive_budget: bool = True,
        temporal_gating: bool = True,
    ) -> None:
        if clf.model is None or clf.encoder is None:
            raise RuntimeError("AdaptivePipeline needs a trained classifier with an encoder")
        self.clf = clf
        self.cfg = cfg or AdaptiveSenseConfig()
        self.adaptive_encoding = bool(adaptive_encoding)
        self.adaptive_budget = bool(adaptive_budget)
        self.temporal_gating = bool(temporal_gating)
        self._last: AdaptiveWindow | None = None
        self.skipped = 0
        self.controller = EventController(self.cfg)
        self.budget = BudgetManager(self.cfg)
        self.monitor = ConfidenceMonitor()
        self._base_threshold_scale = float(getattr(clf.encoder, "threshold_scale", 1.5))
        self._synapses = _synapses(clf.model)

    # ------------------------------------------------------------------ helpers
    def reset(self) -> None:
        self.controller.reset()
        self.budget.reset()
        self.monitor.reset()
        self._last = None
        self.skipped = 0
        self._apply_threshold(1.0)

    def _apply_threshold(self, scale: float) -> None:
        """Scale the encoder's event thresholds (without touching the weights).

        Both knobs move together: the onset threshold and the error-diffusion
        threshold that carries most of the events. The density scale is bounded to
        ``[0.85, 1.3]`` because a measured sweep (``runs/density_sweep.json``) shows
        accuracy collapsing beyond it — the controller steers inside the region the
        network tolerates instead of exploring freely.
        """
        enc = self.clf.encoder
        if hasattr(enc, "threshold_scale"):
            enc.threshold_scale = float(self._base_threshold_scale * scale)
        if hasattr(enc, "density_scale"):
            # scale == 1.0 must reproduce the shipped configuration exactly
            enc.density_scale = float(np.clip(1.0 + 0.2 * (scale - 1.0), 0.85, 1.3))

    def _encode(self, features: np.ndarray) -> np.ndarray:
        assert self.clf.encoder is not None
        return np.asarray(self.clf.encoder.encode(features[None] if features.ndim == 2 else features))

    def _run(self, spikes: np.ndarray, steps: int) -> tuple[np.ndarray, int, int]:
        """Run the network for ``steps`` timesteps; return logits, spikes, events."""
        model = self.clf.model
        assert model is not None
        x = torch.from_numpy(np.asarray(spikes, dtype=np.float32))
        model.eval()
        with torch.no_grad():
            out = model(x[:, :steps], return_output=True)
        total = int(round(float(getattr(out, "total_spikes", 0.0))))
        # a synapse is excited once per presynaptic spike: the event count is the
        # number of hidden spikes weighted by the fan-out of each layer
        fans = [int(fc.out_features) for fc in model.fc[:-1]]
        n_hidden = x.shape[0]
        events = 0.0
        per_layer = getattr(out, "layer_spikes", [])
        for spikes_i, fan in zip(per_layer, fans):
            events += float(spikes_i) * fan
        if not per_layer:                     # fall back to the pooled count
            events = float(total)
        dense = self._synapses * steps * n_hidden
        return out.logits.numpy(), int(total), int(round(events)), dense

    def _probabilities(self, logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(z)
        return (p / p.sum(axis=-1, keepdims=True)).mean(axis=0)

    # ---------------------------------------------------------------- inference
    def predict_features(self, features: np.ndarray) -> AdaptiveWindow:
        """One window: ``features`` is ``(channels, frames)`` or ``(1, channels, frames)``."""
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim == 3:
            feats = feats[0]

        novelty = self.controller.observe(feats)

        # temporal gating: a window that has not changed, after a confident
        # decision, is answered by carrying that decision forward at zero cost
        if self.temporal_gating and self._last is not None:
            previous_conf = float(self.monitor.confidence) if self.monitor.confidences else None
            process, why = self.controller.should_process(
                previous_conf, self._last.label, reference=self.monitor.reference)
            if not process:
                self.skipped += 1
                carried = AdaptiveWindow(
                    label=self._last.label,
                    confidence=previous_conf or self._last.confidence,
                    probabilities=self._last.probabilities,
                    decision=AdaptiveDecision(
                        novelty=novelty,
                        activity=0.0,
                        threshold_scale=1.0,
                        steps=0,
                        event_budget=0,
                        reason="steady",
                        confidence=previous_conf or 0.0,
                        predicted=self._last.label,
                    ),
                    spikes=0,
                    synaptic_events=0,
                    dense_synapses=int(self._synapses * self.cfg.budget_steps[1]),
                    latency_ms=0.0,
                    gated=True,
                    gate_reason=why,
                )
                self.monitor.update(carried.probabilities, int(carried.probabilities.argmax()))
                return carried

        scale = self.controller.threshold_scale if self.adaptive_encoding else 1.0
        self._apply_threshold(scale)
        spikes = self._encode(feats)
        # closed loop: the encoder's realised event density corrects the controller
        if self.adaptive_encoding:
            self.controller.report_density(float(np.mean(spikes)))

        confidence = self.monitor.confidence if self.monitor.confidences else None
        steps = (self.budget.plan(novelty, confidence) if self.adaptive_budget
                 else self.cfg.budget_steps[1])

        import time

        t0 = time.perf_counter()
        logits, n_spikes, events, dense = self._run(spikes, steps)
        latency_ms = (time.perf_counter() - t0) * 1000

        probs = self._probabilities(logits)
        predicted = int(probs.argmax())
        conf = self.monitor.update(probs, predicted)
        label = self.clf.classes[predicted]

        reason = self.controller.reason()
        if confidence is not None and confidence < self.cfg.confidence_floor:
            reason = "ambiguous"
        elif confidence is not None and confidence > self.cfg.confidence_ceiling:
            reason = "confident"

        decision = AdaptiveDecision(
            novelty=novelty,
            activity=float(np.mean(spikes)),
            threshold_scale=scale,
            steps=steps,
            event_budget=int(events),
            reason=reason,
            confidence=conf,
            predicted=label,
        )
        window = AdaptiveWindow(
            label=label,
            confidence=conf,
            probabilities=probs,
            decision=decision,
            spikes=n_spikes,
            synaptic_events=events,
            dense_synapses=dense,
            latency_ms=latency_ms,
        )
        self._last = window
        return window

    def predict_file(self, path: str, duration: float | None = None) -> AdaptiveWindow:
        """Adaptive decision for one audio file (whole clip by default)."""
        from .._core.audio.preprocessing import PreprocessConfig, preprocess

        base = self.clf.preprocess_config
        cfg = base if isinstance(base, PreprocessConfig) else PreprocessConfig(**base)
        if duration is not None:
            cfg = PreprocessConfig(**{**cfg.as_dict(), "duration": float(duration)})
        y = preprocess(path, config=cfg)
        extractor = self.clf._require_trained().extractor
        feats = extractor.extract_waveform(y)
        return self.predict_features(feats)

    # -------------------------------------------------------------- comparison
    def fixed_case(self, features: np.ndarray) -> dict[str, Any]:
        """What the fixed-configuration baseline does on the same features.

        Same model, same encoder settings, full step budget, no adaptation: this
        is the number the adaptive path has to beat on cost at comparable accuracy.
        """
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim == 3:
            feats = feats[0]
        self._apply_threshold(1.0)
        spikes = self._encode(feats)
        # closed loop: the encoder's realised event density corrects the controller
        if self.adaptive_encoding:
            self.controller.report_density(float(np.mean(spikes)))
        steps = self.cfg.budget_steps[1]
        import time

        t0 = time.perf_counter()
        logits, n_spikes, events, dense = self._run(spikes, steps)
        latency_ms = (time.perf_counter() - t0) * 1000
        probs = self._probabilities(logits)
        return {
            "label": self.clf.classes[int(probs.argmax())],
            "confidence": round(float(probs.max()), 4),
            "steps": steps,
            "spikes": int(n_spikes),
            "synaptic_events": int(events),
            "dense_synapses": int(dense),
            "latency_ms": round(latency_ms, 3),
        }
