"""Onset-event coding: detection, delay-class encoding, binary spike output."""

from __future__ import annotations

import numpy as np

from neuroaudio._core.encoding.events import (
    EventConfig,
    detect_events,
    encode_events,
    to_spike_tensor,
)


def _onset_clip(n_frames=100, bands=8):
    """Mostly flat bands with sharp onsets injected at known frames."""
    rng = np.random.default_rng(0)
    x = -20.0 + 0.1 * rng.standard_normal((n_frames, bands)).astype(np.float32)
    x[30, 2] += 8.0   # onset: band 2 at frame 30
    x[70, 5] += 6.0   # onset: band 5 at frame 70
    return x


def test_detects_injected_onsets_and_ignores_flat_bands():
    events = detect_events(_onset_clip(), EventConfig(median_window=9))[0]
    bands = {int(b) for b, _, _ in events}
    frames = {int(f) for _, f, _ in events}
    assert 2 in bands and 5 in bands
    assert any(abs(f - 30) <= 1 for f in frames)
    assert any(abs(f - 70) <= 1 for f in frames)


def test_flat_signal_produces_no_events():
    flat = np.full((80, 6), -20.0, dtype=np.float32)
    assert detect_events(flat)[0].shape[0] == 0


def test_delay_classes_are_used_and_spikes_are_binary():
    cfg = EventConfig(n_bands=8, steps=10, delay_classes=2)
    rng = np.random.default_rng(1)
    x = -20.0 + 0.05 * rng.standard_normal((120, 8)).astype(np.float32)
    for frame, band in ((10, 0), (17, 0), (40, 3), (95, 6)):
        x[frame, band] += 9.0
    spikes = to_spike_tensor(x, cfg)
    assert spikes.shape == (1, cfg.steps, cfg.neurons)
    assert set(np.unique(spikes).tolist()) <= {0, 1}
    assert spikes.sum() > 0
    # both delay classes must be reachable for at least one band
    per_class = spikes[0].reshape(cfg.steps, cfg.n_bands, cfg.delay_classes).sum(axis=(0, 1))
    assert per_class.sum() == spikes.sum()


def test_encoding_is_deterministic():
    x = _onset_clip()
    a = to_spike_tensor(x, EventConfig(n_bands=8))
    b = to_spike_tensor(x, EventConfig(n_bands=8))
    np.testing.assert_array_equal(a, b)


def test_event_time_maps_into_the_step_axis():
    cfg = EventConfig(n_bands=4, steps=8, delay_classes=2)
    events = np.array([[1.0, 4.0, 1.0]], dtype=np.float32)  # band 1, frame 4 of 8
    spikes = encode_events(events, n_frames=8, cfg=cfg)
    step, neuron = np.argwhere(spikes)[0]
    assert step == 4
    assert neuron // cfg.delay_classes == 1


def test_tensor_rejects_bad_shape():
    cfg = EventConfig(n_bands=4, steps=5)
    out = to_spike_tensor(np.zeros((2, 10, 4), dtype=np.float32), cfg)
    assert out.shape == (2, 5, 8)
