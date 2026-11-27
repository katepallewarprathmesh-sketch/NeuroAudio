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
class WindowPrediction:
    start_s: float
    end_s: float
    label: str
    confidence: float
    latency_ms: float
    probs: np.ndarray


@dataclass
class StreamResult:
    windows: list[WindowPrediction]
    window_size_s: float
    overlap: float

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
            "stability": round(self.stability(), 4),
            "latency": self.latency_summary(),
        }


def _windows(y: np.ndarray, sr: int, size_s: float, overlap: float):
    n = int(round(size_s * sr))
    hop = max(1, int(round(n * (1.0 - overlap))))
    if y.shape[0] <= n:
        yield 0, np.pad(y, (0, n - y.shape[0]))
        return
    for start in range(0, y.shape[0] - n + 1, hop):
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
    predictions: list[WindowPrediction] = []
    for start, win in _windows(y, cfg.sample_rate, size, overlap):
        # Reuse the exact file-inference path (features -> normalise -> encode ->
        # model) so streaming predictions match whole-clip predictions.
        feats = classifier.extractor.extract_waveform(win)
        pred = classifier.predict_array(feats)
        predictions.append(
            WindowPrediction(
                start_s=start / cfg.sample_rate,
                end_s=(start + win.shape[0]) / cfg.sample_rate,
                label=pred.label,
                confidence=pred.confidence,
                latency_ms=pred.latency_ms,
                probs=pred.probabilities,
            )
        )
    return StreamResult(windows=predictions, window_size_s=size, overlap=overlap)
