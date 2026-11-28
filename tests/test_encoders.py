"""Spike encoders: shapes, determinism, statistics, serialisation."""

from __future__ import annotations

import numpy as np
import pytest

from neuroaudio._core.encoding.encoders import (
    ENCODERS,
    build_encoder,
    encoder_from_state,
    list_encoders,
    spike_statistics,
)

NATIVE = ["rate", "latency", "population", "delta", "threshold"]


@pytest.fixture()
def feats():
    rng = np.random.default_rng(0)
    return rng.standard_normal((4, 16, 50)).astype(np.float32)


@pytest.mark.parametrize("name", NATIVE)
def test_shapes_and_binary(name, feats):
    enc = build_encoder({"encoder": name, "steps": 40}).fit(feats)
    spikes = enc.encode(feats)
    assert spikes.ndim == 3
    assert spikes.shape[0] == 4 and spikes.shape[1] == 40
    assert spikes.shape[2] == enc.num_neurons
    assert set(np.unique(spikes)) <= {0, 1}
    assert spikes.dtype == np.uint8


@pytest.mark.parametrize("name", NATIVE)
def test_reproducible(name, feats):
    a = build_encoder({"encoder": name, "steps": 30, "seed": 7}).fit(feats)
    b = build_encoder({"encoder": name, "steps": 30, "seed": 7}).fit(feats)
    np.testing.assert_array_equal(a.encode(feats), b.encode(feats))


@pytest.mark.parametrize("name", NATIVE)
def test_state_roundtrip(name, feats):
    enc = build_encoder({"encoder": name, "steps": 30}).fit(feats)
    restored = encoder_from_state(enc.get_state())
    np.testing.assert_array_equal(enc.encode(feats), restored.encode(feats))


def test_fit_is_required(feats):
    enc = build_encoder("rate")
    with pytest.raises(RuntimeError):
        enc.encode(feats)


def test_encoder_registry_lists_all():
    names = {e["name"] for e in list_encoders()}
    assert set(NATIVE) <= names
    assert set(NATIVE) <= set(ENCODERS)
    # extra coders beyond the five native ones: onset-event and multi-channel
    assert set(ENCODERS) - set(NATIVE) <= {"event", "multichannel"}


def test_spike_statistics(feats):
    enc = build_encoder("rate").fit(feats)
    stats = spike_statistics(enc.encode(feats))
    assert 0 < stats["firing_rate"] < 1
    assert stats["total_spikes"] > 0


def test_latency_fires_once_per_neuron(feats):
    enc = build_encoder({"encoder": "latency", "steps": 20, "neurons_per_channel": 4}).fit(feats)
    s = enc.encode(feats)
    # one spike per (sample, neuron) in the latency code
    assert (s.sum(axis=1) <= 1).all()


def test_delta_uses_two_neurons_per_channel(feats):
    enc = build_encoder("delta").fit(feats)
    assert enc.num_neurons == 2 * feats.shape[1]


def test_scale_of_spikes_depends_on_encoder(feats):
    rates = {}
    for name in ["rate", "threshold", "delta"]:
        enc = build_encoder({"encoder": name, "steps": 50}).fit(feats)
        rates[name] = spike_statistics(enc.encode(feats))["firing_rate"]
    assert rates["threshold"] < rates["rate"]


def test_sensor2spike_adapter_if_installed(feats):
    pytest.importorskip("sensor2spike")
    enc = build_encoder(
        {"encoder": "sensor2spike", "encoder_name": "rate", "steps": 30}
    ).fit(feats)
    spikes = enc.encode(feats)
    assert spikes.shape == (4, 30, feats.shape[1])
    restored = encoder_from_state(enc.get_state())
    np.testing.assert_array_equal(spikes, restored.encode(feats))


def test_multichannel_event_encoder_is_binary_and_richer(feats):
    from neuroaudio._core.encoding.encoders import MultichannelEventEncoder

    enc = MultichannelEventEncoder(steps=50, power_neurons=4).fit(feats)
    n, bands = feats.shape[0], feats.shape[1]
    spikes = enc.encode(feats)
    assert spikes.shape == (n, 50, bands * (enc.delay_classes + 2) + bands * enc.power_neurons)
    assert set(np.unique(spikes)) <= {0, 1}
    # three channel families are present: onsets, sigma-delta and band power
    onset = spikes[:, :, : bands * enc.delay_classes]
    delta = spikes[:, :, bands * enc.delay_classes : bands * (enc.delay_classes + 2)]
    power = spikes[:, :, bands * (enc.delay_classes + 2) :]
    assert onset.sum() > 0 and delta.sum() > 0 and power.sum() > 0
    assert enc.config()["encoder"] == "multichannel"
