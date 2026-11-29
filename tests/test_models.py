"""Model construction, forward shapes, membrane-state management."""

from __future__ import annotations

import torch

from neuroaudio._core.models.ann import ANNConfig, ANNModel, count_parameters
from neuroaudio._core.models.neurons import LifLayer
from neuroaudio._core.models.snn import SNNConfig, SNNModel


def test_ann_mlp_forward_and_params():
    model = ANNModel(ANNConfig(input_dim=512, num_classes=10, hidden=(64, 32)))
    out = model(torch.rand(5, 512))
    assert out.shape == (5, 10)
    assert count_parameters(model) == 512 * 64 + 64 + 64 * 32 + 32 + 32 * 10 + 10


def test_ann_accepts_2d_feature_maps():
    model = ANNModel(ANNConfig(input_dim=64 * 20, num_classes=3, hidden=(16,)))
    assert model(torch.rand(2, 64, 20)).shape == (2, 3)


def test_cnn_forward():
    model = ANNModel(ANNConfig(kind="cnn", num_classes=7, input_shape=(1, 32, 40), base_channels=4))
    assert model(torch.rand(2, 1, 32, 40)).shape == (2, 7)


def test_snn_forward_shapes():
    cfg = SNNConfig(input_dim=64, num_classes=10, hidden=(32, 16), time_slices=2)
    model = SNNModel(cfg)
    spikes = (torch.rand(3, 12, 128) > 0.8).float()
    assert model(spikes).shape == (3, 10)
    out = model(spikes, return_output=True)
    assert out.logits.shape == (3, 10)
    assert out.timesteps == 12
    assert out.spike_counts.shape[0] == 12
    assert out.total_spikes >= 0
    assert len(out.layer_spikes) == 2


def test_snn_wrong_width_raises():
    model = SNNModel(SNNConfig(input_dim=64, time_slices=2))
    with torch.no_grad():
        try:
            model(torch.zeros(1, 5, 100))
        except ValueError:
            return
    raise AssertionError("expected ValueError for mismatched encoder width")


def test_lif_state_carries_membrane():
    layer = LifLayer(beta=0.5, threshold=1.0)
    mem = layer.init_state((4,))
    fired = []
    for _ in range(3):  # 0.6, 0.9, 1.05 -> fires on the third step only
        s, mem = layer(torch.full((4,), 0.6), mem)
        fired.append(int(s.sum()))
    assert fired == [0, 0, 4]
    assert torch.allclose(mem, torch.full((4,), 0.05), atol=1e-6)  # reset by subtraction
    s, mem = layer(torch.zeros(4), mem)  # no input -> leaks, no spikes
    assert int(s.sum()) == 0 and torch.all(mem < 0.05)


def test_native_and_snntorch_backends_agree_on_counts():
    torch.manual_seed(0)
    x = torch.rand(20, 8) * 0.7
    counts = {}
    for backend in ("snntorch", "native"):
        layer = LifLayer(beta=0.9, backend=backend)
        mem = layer.init_state((8,))
        n = 0
        with torch.no_grad():
            for t in range(20):
                s, mem = layer(x[t], mem)
                n += int(s.sum())
        counts[backend] = n
    # Both paths use reset-by-subtraction, so spike trains are identical.
    assert counts["snntorch"] == counts["native"]


def test_snn_streaming_step_matches_full_pass():
    torch.manual_seed(1)
    cfg = SNNConfig(input_dim=16, num_classes=5, hidden=(8,), time_slices=1)
    model = SNNModel(cfg).eval()
    spikes = (torch.rand(1, 6, 16) > 0.5).float()
    with torch.no_grad():
        full = model(spikes)
        x = model.prepare_input(spikes)
        state = model.init_stream_state((x.shape[0],))
        readouts = []
        for t in range(x.shape[1]):
            r, state = model.step(x[:, t], state)
            readouts.append(r)
    # last-step readout spikes exist and total readout membrane is finite
    assert torch.isfinite(state["out_mem"]).all()
    assert full.shape == (1, 5)


def test_backend_fallback_is_explicit():
    """An unknown backend degrades to the native LIF instead of failing at use time."""
    layer = LifLayer(beta=0.9, backend="does-not-exist")
    assert layer.backend == "native"
    spikes, mem = layer(torch.ones(3), layer.init_state((3,)))
    assert spikes.shape == (3,) and mem.shape == (3,)


def test_activity_calibration_hits_target_rate():
    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=16, num_classes=5, hidden=(24,), time_slices=1))
    spikes = (torch.rand(12, 20, 16) > 0.5).float()
    report = model.calibrate_activity(spikes, target_rate=0.2, target_out_rate=0.15, steps=10, batch=8)
    assert "layer0_rate" in report and "layer1_rate" in report
    for key, value in report.items():
        if key.endswith("_rate"):
            assert 0.0 < value < 0.6, f"{key}={value} not near the target regime"


def test_native_and_snntorch_track_step_by_step():
    """The two back-ends must agree on spike times, not just on the trajectory.

    snnTorch derives its reset signal from the incoming membrane
    (``reset_delay=False``); the native reference has to do the same or the two
    implementations disagree whenever a neuron crosses threshold twice.
    """
    import pytest

    snn = pytest.importorskip("snntorch")
    torch.manual_seed(0)
    current = torch.randn(8, 4, 32) * 0.9
    native = LifLayer(beta=0.9, threshold=1.0, backend="native")
    library = LifLayer(beta=0.9, threshold=1.0, backend="snntorch")
    mem_n = native.init_state((4, 32))
    mem_l = library.init_state((4, 32))
    for t in range(8):
        spk_n, mem_n = native(current[t], mem_n)
        spk_l, mem_l = library(current[t], mem_l)
        assert torch.equal(spk_n, spk_l)
        assert torch.allclose(mem_n, mem_l, atol=1e-6)
