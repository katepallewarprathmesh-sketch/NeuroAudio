"""The `neuroaudio hardware` command and its helper plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from neuroaudio.cli import build_parser, main
from neuroaudio._core.models.snn import SNNConfig, SNNModel


def test_hardware_subcommand_is_registered():
    parser = build_parser()
    args = parser.parse_args(["hardware", "some_run", "--bits", "8", "--state-bits", "16"])
    assert args.command == "hardware"
    assert args.run_dir == "some_run"
    assert args.bits == 8 and args.state_bits == 16


def test_hardware_report_helpers_produce_a_labelled_document():
    from neuroaudio._core.deploy.hardware import hardware_document

    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=8, num_classes=4, hidden=(10, 6), time_slices=1))
    spikes = (torch.rand(6, 12, 8) > 0.5).float()
    model.calibrate_activity(spikes)
    doc = hardware_document(model, spikes, activity={"spikes_per_sample": 40.0}, repeats=2)
    assert doc["energy"]["energy_is_estimate"] is True
    assert doc["latency"]["kind"] == "measured"
    assert doc["compute"]["event_driven_synaptic_operations"] < doc["compute"]["dense_synaptic_operations"]


def test_hardware_cli_writes_json(tmp_path, monkeypatch):
    """End-to-end: build a tiny checkpoint, run the CLI, read the JSON back."""
    from neuroaudio.api import AudioClassifier

    clf = AudioClassifier(architecture="snn", encoder="population", hidden=(12, 8),
                          steps=20, neurons_per_channel=4, time_slices=1,
                          run_dir=tmp_path / "run", cache_dir=tmp_path / "cache")
    from neuroaudio._core.encoding.encoders import build_encoder

    spikes = (torch.rand(8, 20, 64 * 4) > 0.5).float()
    # the encoder must be fitted (and the scale stored) before it can encode
    encoder = build_encoder({"encoder": "population", "steps": 20, "neurons_per_channel": 4})
    # feature geometry (channels, frames) must match the model's feature config
    encoder.fit(np.random.default_rng(0).normal(size=(8, 64, 216)).astype(np.float32))
    clf.encoder = encoder
    clf.classes = tuple(f"c{i}" for i in range(4))
    clf.model = clf._build_model(spikes.shape[-1], 4)
    clf.calibration = clf.model.calibrate_activity(spikes)
    clf._save()

    out = tmp_path / "report.json"
    code = main(["hardware", str(tmp_path / "run"), "--out", str(out), "--samples", "8"])
    assert code == 0
    doc = json.loads(out.read_text())
    for key in ("memory", "compute", "latency", "energy", "quantization"):
        assert key in doc
    assert doc["energy"]["energy_is_estimate"] is True
