"""Streaming inference simulation (spec §4.8).

Feeds a prerecorded waveform to the classifier in overlapping windows,
maintaining SNN temporal state across steps of a window and reporting
incremental predictions, prediction stability, and per-window processing
latency. No physical microphone is involved.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.preprocessing import load_audio
from .classifier import Pipeline

__all__ = ["WindowPrediction", "StreamResult", "stream_file"]


@dataclass
class WindowPrediction:  # noqa: D101
    start_s: float
    end_s: float
    label: str
    confidence: float
    latency_ms: float
    probs: np.ndarray
    margin: float = 0.0
    calibrated_confidence: float = 0.0
    fidelity: float = 1.0
    demo: bool = False


@dataclass
class StreamResult:
    windows: list[WindowPrediction]
    window_size_s: float
    overlap: float
    demo_mode: bool = False
    transform: str = "none"

    @property
    def fidelities(self) -> list[float]:
        """Per-window share of frames the model actually attends to.

        With time-stretched windows the feature geometry matches training and
        every frame is in-distribution (1.0). With padded windows only the
        frames overlapping the true audio are, so the caller can judge how much
        of each decision rests on real signal.
        """
        return [w.fidelity for w in self.windows]

    @property
    def mean_fidelity(self) -> float:
        return float(np.mean(self.fidelities)) if self.windows else 0.0

    @property
    def labels(self) -> list[str]:
        return [w.label for w in self.windows]

    def consensus(self) -> tuple[str, float]:
        """Majority label across windows and its vote share."""
        if not self.windows:
            return "", 0.0
        counts: dict[str, int] = {}
        for w in self.windows:
            counts[w.label] = counts.get(w.label, 0) + 1
        label = max(counts, key=counts.get)
        return label, counts[label] / len(self.windows)

    def mean_probabilities(self) -> np.ndarray:
        """Window-averaged class probabilities (steadier than majority voting)."""
        if not self.windows:
            return np.zeros(0, dtype=np.float32)
        return np.mean(np.stack([w.probs for w in self.windows]), axis=0)

    def aggregate_label(self, classes: tuple[str, ...] | list[str]) -> tuple[str, float]:
        """Clip-level decision by averaging window posteriors."""
        probs = self.mean_probabilities()
        if probs.size == 0:
            return "", 0.0
        idx = int(np.argmax(probs))
        return str(classes[idx]), float(probs[idx])

    def smoothed_labels(self, min_votes: int = 2) -> list[str]:
        """Per-window labels with isolated single-window flips removed.

        A label change that persists for one window only is almost always an
        artefact of window boundaries; requiring ``min_votes`` consecutive
        windows gives a stable timeline for downstream consumers.
        """
        labels = self.labels
        if not labels:
            return []
        out = list(labels)
        run_start = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[run_start]:
                if i - run_start < min_votes:
                    fill = out[run_start - 1] if run_start else (out[i] if i < len(out) else labels[run_start])
                    for j in range(run_start, i):
                        out[j] = fill
                run_start = i
        return out

    def stability(self) -> float:
        """1 - normalised number of label changes between consecutive windows."""
        labels = self.labels
        if len(labels) < 2:
            return 1.0
        changes = sum(a != b for a, b in zip(labels[:-1], labels[1:]))
        return 1.0 - changes / (len(labels) - 1)

    def latency_summary(self) -> dict[str, float]:
        lat = np.array([w.latency_ms for w in self.windows])
        return {
            "mean_ms": float(lat.mean()),
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "max_ms": float(lat.max()),
        }

    def summary(self) -> dict[str, Any]:
        label, share = self.consensus()
        return {
            "num_windows": len(self.windows),
            "window_size_s": self.window_size_s,
            "overlap": self.overlap,
            "consensus_label": label,
            "vote_share": round(share, 4),
            "mean_window_confidence": round(float(np.mean([w.confidence for w in self.windows])), 4)
            if self.windows
            else 0.0,
            "stability": round(self.stability(), 4),
            "mean_fidelity": round(self.mean_fidelity, 4),
            "demo_mode": self.demo_mode,
            "transform": self.transform,
            "latency": self.latency_summary(),
        }


def _windows(y: np.ndarray, sr: int, size_s: float, overlap: float):
    """Sliding windows covering the whole signal, including a final tail window.

    The last window is aligned to the end of the signal, so the tail of a clip
    is always analysed instead of being silently dropped when the length is not
    an exact multiple of the hop.
    """
    n = int(round(size_s * sr))
    hop = max(1, int(round(n * (1.0 - overlap))))
    if y.shape[0] <= n:
        yield 0, np.pad(y, (0, n - y.shape[0]), mode="reflect" if y.size > 1 else "constant")
        return
    starts = list(range(0, y.shape[0] - n + 1, hop))
    if starts[-1] + n < y.shape[0]:
        starts.append(y.shape[0] - n)  # tail window aligned to the signal end
    for start in starts:
        yield start, y[start : start + n]


def stream_file(
    classifier: Pipeline,
    audio_path: str | Path,
    window_s: float | None = None,
    overlap: float = 0.5,
) -> StreamResult:
    """Classify a file window by window (default window = model input duration)."""
    size = window_s or classifier.preprocess_config.duration
    cfg = classifier.preprocess_config
    y = load_audio(audio_path, cfg)
    # Use the window-aware view so short analysis windows still produce the
    # frame geometry the model was trained on.
    pipe = classifier if abs(size - cfg.duration) < 1e-9 else classifier.with_window(size, overlap)
    requested = int(round(size * cfg.sample_rate))
    predictions: list[WindowPrediction] = []
    for start, win in _windows(y, cfg.sample_rate, size, overlap):
        pred = pipe.predict_signal(win, cfg.sample_rate)
        fidelity = float(min(1.0, win.shape[0] / max(requested, 1)))
        predictions.append(
            WindowPrediction(
                start_s=start / cfg.sample_rate,
                end_s=(start + win.shape[0]) / cfg.sample_rate,
                label=pred.label,
                confidence=pred.confidence,
                latency_ms=pred.latency_ms,
                probs=pred.probabilities,
                margin=pred.margin,
                calibrated_confidence=pred.calibrated_confidence,
                fidelity=fidelity,
                demo=bool(getattr(pipe, "demo_mode", False)),
            )
        )
    return StreamResult(
        windows=predictions,
        window_size_s=size,
        overlap=overlap,
        demo_mode=bool(getattr(pipe, "demo_mode", False)),
        transform=str(getattr(pipe, "transform", "none")),
    )
