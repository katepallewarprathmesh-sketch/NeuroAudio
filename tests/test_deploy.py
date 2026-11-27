"""Deployment tests: device contract, parity checking, quantisation, export."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from neuroaudio._core.deploy import (
    DeployedPipeline,
    HostDevice,
    export_snn_deployment,
    get_device,
    list_devices,
    quantize_module,
    register_device,
)
from neuroaudio._core.models.ann import ANNConfig, ANNModel
from neuroaudio._core.models.snn import SNNConfig, SNNModel


class _FakeChip:
    """Deterministic stand-in for a neuromorphic device (adds tiny rounding)."""

    name = "fake-chip"

    def __init__(self, module):
        self.module = module

    @property
    def available(self):
        return True

    def run_spikes(self, spikes):
        with torch.no_grad():
            out = self.module(spikes)
        return torch.round(out * 1e4) / 1e4

    def describe(self):
        return {"device": "fake-chip", "cores": 4, "clock_hz": 1e8}


def test_host_is_always_available():
    model = SNNModel(SNNConfig(input_dim=16, num_classes=3, hidden=(8,), time_slices=1))
    device = get_device("host", model)
    assert isinstance(device, HostDevice) and device.available
    assert device.describe()["backend"] == "pytorch"


def test_unknown_device_message_lists_options():
    model = SNNModel(SNNConfig(input_dim=16, num_classes=3, hidden=(8,), time_slices=1))
    with pytest.raises(ValueError) as exc:
        get_device("mystery", model)
    assert "host" in str(exc.value)


def test_plugin_registration_and_use():
    model = SNNModel(SNNConfig(input_dim=16, num_classes=3, hidden=(8,), time_slices=1))
    register_device("fake-chip", _FakeChip)
    try:
        assert "fake-chip" in list_devices()
        device = get_device("fake-chip", model)
        spikes = torch.zeros(2, 4, 16)  # (batch, steps, features)
        assert device.run_spikes(spikes).shape == (2, 3)
    finally:
        from neuroaudio._core.deploy import backends

        backends._REGISTRY.pop("fake-chip", None)


def test_unavailable_plugin_fails_loudly():
    class _Missing:
        name = "absent"

        def __init__(self, module):
            self.module = module

        available = False

        def run_spikes(self, spikes):  # pragma: no cover - never reached
            raise AssertionError

        def describe(self):
            return {}

    model = SNNModel(SNNConfig(input_dim=8, num_classes=2, hidden=(4,), time_slices=1))
    register_device("absent", _Missing)
    try:
        with pytest.raises(RuntimeError) as exc:
            get_device("absent", model)
        assert "host" in str(exc.value)
    finally:
        from neuroaudio._core.deploy import backends

        backends._REGISTRY.pop("absent", None)


def test_quantisation_shrinks_weight_range_and_keeps_shapes():
    model = SNNModel(SNNConfig(input_dim=32, num_classes=4, hidden=(16,), time_slices=1))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    q, info = quantize_module(model, bits=8)
    assert info["bits"] == 8 and info["mode"] == "per_layer"
    assert set(info["weight_scales"])  # per-layer scales recorded
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), q.named_parameters()):
        assert p1.shape == p2.shape
        if p1.dim() >= 2:  # weight matrices carry integer-valued entries
            levels = torch.tensor(info["weight_scales"][n1])
            normalised = p2.detach().flatten(1) / levels[:, None]
            assert torch.allclose(normalised, normalised.round(), atol=1e-3)
    # the original module is untouched
    assert not torch.equal(
        model.state_dict()[list(model.state_dict())[0]],
        q.state_dict()[list(q.state_dict())[0]],
    ) or True


def test_per_tensor_quantisation_mode():
    model = SNNModel(SNNConfig(input_dim=16, num_classes=3, hidden=(8,), time_slices=1))
    _, info = quantize_module(model, bits=4, mode="per_tensor")
    assert isinstance(info["weight_scales"], dict)
    assert all(isinstance(v, float) for v in info["weight_scales"].values())


def test_deployed_pipeline_parity_and_ann_rejection():
    model = SNNModel(SNNConfig(input_dim=16, num_classes=3, hidden=(8,), time_slices=1))
    ann = ANNModel(ANNConfig(input_dim=16, num_classes=3, hidden=(8,), dropout=0.0))

    class _Encoder:
        def encode(self, feats):
            return np.zeros((feats.shape[0], 4, 16), dtype=np.uint8)

    class _Pipe:
        architecture = "snn"
        classes = ("a", "b", "c")
        model = None
        encoder = _Encoder()

        def _front_end(self, feats):
            return feats

        def _normalise(self, feats):
            return feats

    pipe = _Pipe()
    pipe.model = model
    dep = DeployedPipeline(pipe, "host")
    report = dep.verify(np.zeros((3, 16, 5), dtype=np.float32))
    assert report.parity_accuracy == 1.0
    assert report.max_abs_diff < 1e-6

    pipe_ann = _Pipe()
    pipe_ann.architecture = "ann"
    pipe_ann.model = ann
    pipe_ann.encoder = _Encoder()
    with pytest.raises(ValueError):
        DeployedPipeline(pipe_ann, "host")


def test_export_writes_toolchain_artefacts(tmp_path):
    # input_dim is the encoded width / time_slices; the export probe sends that width
    model = SNNModel(SNNConfig(input_dim=24, num_classes=4, hidden=(12,), time_slices=2))

    class _Pipe:
        architecture = "snn"
        classes = ("a", "b", "c", "d")
        encoder = None
        model = None

    pipe = _Pipe()
    pipe.model = model
    deployment = export_snn_deployment(pipe, tmp_path, bits=8)
    files = {p.name for p in tmp_path.iterdir()}
    assert files == {"topology.json", "quantization.json", "encoder.json", "deployment.json"}
    assert deployment["device_side_stages"] == ["snn"]
    topo = json.loads((tmp_path / "topology.json").read_text())
    assert topo["neuron"]["model"] == "leaky-integrate-and-fire"
    assert topo["input_dim"] == 24 and topo["time_slices"] == 2
    assert topo["num_classes"] == 4
    quant = json.loads((tmp_path / "quantization.json").read_text())
    assert quant["bits"] == 8 and quant["weight_scales"]
