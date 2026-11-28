"""Event-coded audio: onset timing instead of frame-by-frame spike trains.

Why this exists
---------------
Feeding a spiking classifier with ``frames x mels`` spike trains is wasteful for
audio: most frames carry no new information, so the first layer burns its
synapses on near-duplicate inputs. Neuromorphic audio systems (cochlear-model
front-ends, event-based keyword spotting, spike-driven detection pipelines) use
the opposite convention: **an event carries its identity and its time**.

This module implements that convention in the terms a digital-neuron network
understands:

* :func:`detect_events` finds onsets per mel band — rising spectral flux that
  clears a local median threshold — and returns ``(band, time_step)`` events.
* :func:`encode_events` maps those events onto input neurons with **delay
  coding**: each event becomes a small burst of spikes whose onset time encodes
  the event's sub-step timing (``delay_classes`` levels). Neurons are shared
  between delay classes exactly like a hardware delay line, and a neuron may fire
  at most once per step.
* :func:`to_spike_tensor` produces the ``(batch, steps, neurons)`` binary tensor
  every encoder and the SNN already consume.

The consequence that matters for a spiking product: the input tensor is **binary
by construction**. Integer-quantised synapses then hold ``-1/0/+1``-style weights
with no loss of information, and the whole first layer is representable as
connections with a delay — the shape of an event-driven accelerator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["EventConfig", "detect_events", "encode_events", "to_spike_tensor"]


@dataclass(frozen=True)
class EventConfig:
    """Front-end parameters for onset-event detection and delay coding."""

    n_bands: int = 64          # mel bands, one input-neuron block per band
    steps: int = 50            # spike-train time steps handed to the network
    delay_classes: int = 2     # onset-timing quantisation (2 = first/second half)
    threshold_scale: float = 1.5   # onset threshold = scale x local median flux
    median_window: int = 9     # frames used for the local median
    max_events_per_band: int = 6   # onset budget per band (spread over the clip)
    refractory_frames: int = 2     # merge onsets closer than this
    min_separation_fraction: float = 0.25  # min gap between kept onsets, x clip/max_events
    burst_steps: int = 3       # consecutive spikes per event (input current pulse)

    def as_dict(self) -> dict:
        return {
            "n_bands": self.n_bands,
            "steps": self.steps,
            "delay_classes": self.delay_classes,
            "threshold_scale": self.threshold_scale,
            "median_window": self.median_window,
            "max_events_per_band": self.max_events_per_band,
            "refractory_frames": self.refractory_frames,
            "min_separation_fraction": self.min_separation_fraction,
            "burst_steps": self.burst_steps,
        }

    @property
    def neurons(self) -> int:
        return self.n_bands * self.delay_classes


def _local_median(x: np.ndarray, window: int) -> np.ndarray:
    """Running median along the frame axis (edge-padded), per band."""
    pad = window // 2
    padded = np.pad(x, ((0, 0), (pad, pad)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=1)
    return np.median(windows, axis=-1)


def detect_events(features: np.ndarray, cfg: EventConfig = EventConfig()) -> list[np.ndarray]:
    """``(frames, bands)`` log-Mel -> per-clip ``(n_events, 3)`` arrays.

    Each event row is ``(band, frame, strength)``: a positive spectral-flux
    maximum that clears ``threshold_scale`` times the local median flux.
    """
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 3:
        return [detect_events(x[i], cfg)[0] for i in range(x.shape[0])]
    flux = np.diff(x, axis=0, prepend=x[:1])
    flux = np.maximum(flux, 0.0).T  # (bands, frames)
    # per-band normalisation: a quiet band's transients matter as much as a loud
    # band's, otherwise every event in the clip comes from the loudest passage
    # log compression first: one clip can contain a single deafening transient
    # that would otherwise dominate every percentile and hide all other onsets
    flux = np.log1p(flux)
    band_scale = np.percentile(flux, 98, axis=1, keepdims=True) + 1e-6
    flux = flux / band_scale
    threshold = cfg.threshold_scale * _local_median(flux, cfg.median_window) + 0.10
    above = flux > threshold

    n_frames = flux.shape[1]
    # spread the per-band budget across the clip so events describe the whole
    # recording instead of one loud burst
    separation = max(
        cfg.refractory_frames,
        int(cfg.min_separation_fraction * n_frames / max(cfg.max_events_per_band, 1)),
    )
    events = []
    for band in range(flux.shape[0]):
        idx = np.flatnonzero(above[band])
        if idx.size == 0:
            continue
        # greedy non-maximum suppression with a refractory + separation window
        order = idx[np.argsort(flux[band, idx])[::-1]]
        kept: list[int] = []
        for frame in order:
            if all(abs(int(frame) - k) >= separation for k in kept):
                kept.append(int(frame))
        kept = kept[: cfg.max_events_per_band]
        for frame in kept:
            events.append((band, frame, float(flux[band, frame])))
    if not events:
        return [np.zeros((0, 3), dtype=np.float32)]
    events.sort(key=lambda e: e[1])
    return [np.asarray(events, dtype=np.float32)]


def encode_events(
    events: np.ndarray,
    n_frames: int,
    cfg: EventConfig = EventConfig(),
) -> np.ndarray:
    """Event list -> ``(steps, neurons)`` binary delay-coded spike train.

    For every event, the frame index is mapped onto the simulated time axis
    (``steps`` bins) and its sub-step phase selects the delay class:

    * phase ``0`` -> the neuron of delay class 0 fires at the event's step;
    * phase ``1`` -> the neuron of delay class 1 fires at that same step.

    Delay classes model the fact that in a delay-line input stage the *arrival
    time* carries the information, while the synapse weight stays fixed.
    """
    steps, neurons = cfg.steps, cfg.neurons
    out = np.zeros((steps, neurons), dtype=np.uint8)
    if events.size == 0:
        return out
    frames_per_step = max(n_frames, 1) / steps
    for band, frame, _strength in events:
        step = int(min(steps - 1, max(0, frame / frames_per_step)))
        phase = (frame / frames_per_step) - step
        delay = int(min(cfg.delay_classes - 1, phase * cfg.delay_classes))
        neuron = int(band) * cfg.delay_classes + delay
        for k in range(max(1, cfg.burst_steps)):
            if step + k < steps and out[step + k, neuron] == 0:
                out[step + k, neuron] = 1
    return out


def to_spike_tensor(
    batch_features: np.ndarray,
    cfg: EventConfig = EventConfig(),
) -> np.ndarray:
    """``(batch, frames, bands) or (batch, bands, frames)`` -> ``(batch, steps, neurons)``.

    Feature maps are accepted in either orientation; the frame axis is detected
    as the longer one (audio always has more frames than mel bands at 5 s).
    """
    x = np.asarray(batch_features, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    n_frames = x.shape[1] if x.shape[1] >= x.shape[2] else x.shape[2]
    out = np.zeros((x.shape[0], cfg.steps, cfg.neurons), dtype=np.uint8)
    for i in range(x.shape[0]):
        clip = x[i]
        if clip.shape[0] < clip.shape[1]:  # (bands, frames) -> (frames, bands)
            clip = clip.T
        band_idx = np.linspace(0, clip.shape[1] - 1, cfg.n_bands).round().astype(int)
        clip = clip[:, band_idx]
        events = detect_events(clip, cfg)[0]
        out[i] = encode_events(events, clip.shape[0], cfg)
    return out
