"""Experimental-protocol tests: identical samples, seeds, encoder comparison, profiling.

These are deliberately small (synthetic ESC-50-shaped data, 1-2 epochs) but they
assert the properties the spec's experimental criteria require.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroaudio._core.data.dataset import ESC50
from neuroaudio._core.data.loader import split_features
from neuroaudio._core.encoding.encoders import build_encoder
from neuroaudio._core.evaluation.metrics import classification_metrics
from neuroaudio._core.evaluation.profiling import measure_model, snn_activity
from neuroaudio._core.export.neurobench import to_neurobench_record
from neuroaudio._core.models.ann import ANNConfig, ANNModel
from neuroaudio._core.models.snn import SNNConfig, SNNModel


@pytest.fixture(scope="module")
def prepared(mini_esc50, tmp_path_factory):
    ds = ESC50(mini_esc50, expected_samples=60)
    split = ds.split()
    cache = tmp_path_factory.mktemp("cache")
    train_fs, val_fs, test_fs = split_features(
        ds, split, {"kind": "logmel", "n_mels": 16, "n_fft": 256, "hop_length": 256,
                    "win_length": 256}, cache
    )
    return ds, split, train_fs, val_fs, test_fs


def test_all_models_see_identical_test_samples(prepared):
    """Same clip IDs and targets regardless of encoder/architecture."""
    ds, split, train_fs, val_fs, test_fs = prepared
    train2, val2, test2 = split_features(
        ds, split, {"kind": "mfcc", "n_mfcc": 20, "n_fft": 256, "hop_length": 256,
                    "win_length": 256}, ds.root / "cache2"
    )
    assert test_fs.clip_ids == test2.clip_ids
    np.testing.assert_array_equal(test_fs.targets, test2.targets)
    assert [s.clip_id for s in split.test] == test_fs.clip_ids


def test_encoder_comparison_is_fair(prepared):
    """All encoders consume the same features and emit the same interface."""
    _, _, train_fs, _, _ = prepared
    widths = {}
    for name in ["rate", "latency", "population", "delta", "threshold"]:
        enc = build_encoder({"encoder": name, "steps": 10, "neurons_per_channel": 4}).fit(train_fs.features)
        spikes = enc.encode(train_fs.features[:4])
        assert spikes.shape[0] == 4 and spikes.shape[1] == 10
        assert spikes.dtype == np.uint8
        widths[name] = spikes.shape[2]
        assert widths[name] == enc.num_neurons
        assert spikes.sum() > 0
    # widths differ by design, but the SNN builder adapts to whichever is used
    assert len(set(widths.values())) > 1


def test_metrics_are_consistent(prepared):
    _, _, _, _, test_fs = prepared
    preds = test_fs.targets.copy()
    metrics = classification_metrics(test_fs.targets, preds, classes=test_fs.classes)
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.f1_macro == pytest.approx(1.0)
    assert metrics.confusion.shape == (4, 4)
    assert set(metrics.per_class) == set(test_fs.classes)


def test_profiling_reports_counts_not_energy(prepared):
    _, _, train_fs, _, _ = prepared
    enc = build_encoder({"encoder": "rate", "steps": 8}).fit(train_fs.features)
    spikes = torch.from_numpy(enc.encode(train_fs.features[:8]).astype(np.float32))
    model = SNNModel(SNNConfig(input_dim=spikes.shape[-1], num_classes=4, hidden=(16,),
                              time_slices=1)).eval()
    footprint = measure_model(model)
    assert footprint["parameters"] > 0
    assert footprint["weight_mb"] > 0
    act = snn_activity(model, spikes)
    for key in ("total_spikes", "synops", "neuron_updates", "mean_firing_rate",
                "ann_equivalent_macs", "synops_over_macs"):
        assert key in act
    assert act["synops"] >= 0 and 0 <= act["mean_firing_rate"] <= 1
    record = to_neurobench_record(
        {
            "architecture": "snn",
            "encoder": "rate",
            "dataset": {"name": "esc50"},
            "classification": {"accuracy": 0.1, "f1_macro": 0.1},
            "footprint": footprint,
            "compute": {},
            "neuromorphic": act,
        }
    )
    assert record["measured"]["energy"] is None  # never claimed


def test_same_seed_same_encoder_spikes(prepared):
    _, _, train_fs, _, _ = prepared
    a = build_encoder({"encoder": "rate", "steps": 8, "seed": 3}).fit(train_fs.features)
    b = build_encoder({"encoder": "rate", "steps": 8, "seed": 3}).fit(train_fs.features)
    np.testing.assert_array_equal(a.encode(train_fs.features), b.encode(train_fs.features))


def test_parameter_budget_of_ann_baseline(prepared):
    _, _, train_fs, _, _ = prepared
    width = int(np.prod(train_fs.features.shape[1:]))
    small = ANNModel(ANNConfig(input_dim=width, num_classes=4, hidden=(16,)))
    big = ANNModel(ANNConfig(input_dim=width, num_classes=4, hidden=(64, 32)))
    assert sum(p.numel() for p in big.parameters()) > sum(p.numel() for p in small.parameters())
