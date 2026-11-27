"""Integration: audio -> features -> encoding -> model -> prediction -> checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from neuroaudio._core.audio.features import build_extractor
from neuroaudio.api import AudioClassifier
from neuroaudio._core.data.dataset import ESC50
from neuroaudio._core.data.loader import split_features
from neuroaudio._core.encoding.encoders import build_encoder
from neuroaudio._core.inference.classifier import Pipeline, save_checkpoint
from neuroaudio._core.inference.streaming import stream_file
from neuroaudio._core.models.ann import ANNConfig, ANNModel
from neuroaudio._core.models.snn import SNNConfig, SNNModel
from neuroaudio._core.models.training import TrainConfig, fit_ann, fit_snn


@pytest.fixture(scope="module")
def mini(mini_esc50):
    return ESC50(mini_esc50, expected_samples=60)


@pytest.fixture(scope="module")
def featurised(mini, tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    split = mini.split()
    fs = split_features(mini, split, {"kind": "logmel", "n_mels": 16, "n_fft": 256,
                                     "hop_length": 256, "win_length": 256}, cache)
    return mini, split, fs


def _stats(fs_list):
    mean = fs_list[0].features.mean(axis=(0, 2), keepdims=False)
    std = fs_list[0].features.std(axis=(0, 2))
    return {"mean": mean.tolist(), "std": std.tolist()}


def test_ann_training_reduces_loss(featurised, tmp_path):
    mini, split, (train_fs, val_fs, test_fs) = featurised
    x = torch.from_numpy(train_fs.features.reshape(len(train_fs), -1)).float()
    y = torch.from_numpy(train_fs.targets.astype(np.int64))
    model = ANNModel(ANNConfig(input_dim=x.shape[1], num_classes=4, hidden=(32,), dropout=0.0))
    history, info = fit_ann(model, x, y, x, y, TrainConfig(epochs=12, batch_size=8, lr=3e-3, patience=0, seed=0))
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert info["epochs_run"] == 12


def test_snn_training_on_spikes(featurised):
    mini, split, (train_fs, val_fs, test_fs) = featurised
    enc = build_encoder({"encoder": "rate", "steps": 12}).fit(train_fs.features)
    spikes = torch.from_numpy(enc.encode(train_fs.features).astype(np.float32))
    y = torch.from_numpy(train_fs.targets.astype(np.int64))
    model = SNNModel(SNNConfig(input_dim=spikes.shape[-1], num_classes=4, hidden=(16,),
                              time_slices=1, dropout=0.0))
    history, _ = fit_snn(model, spikes, y, spikes, y,
                         TrainConfig(epochs=4, batch_size=8, lr=3e-3, patience=0, seed=0))
    assert len(history["train_loss"]) == 4
    assert np.isfinite(history["train_loss"]).all()


def test_pipeline_predict_matches_checkpoint_reload(featurised, tmp_path, mini_esc50):
    mini, split, (train_fs, val_fs, test_fs) = featurised
    encoder = build_encoder({"encoder": "rate", "steps": 12}).fit(train_fs.features)
    model = SNNModel(SNNConfig(input_dim=encoder.num_neurons, num_classes=4,
                              hidden=(16,), time_slices=1, dropout=0.0))
    feature_config = {"kind": "logmel", "n_mels": 16, "n_fft": 256, "hop_length": 256, "win_length": 256}
    pipe = Pipeline("snn", model, tuple(train_fs.classes), feature_config, encoder=encoder,
                    normalization=_stats([train_fs]), preprocess_config={"sample_rate": 22050, "duration": 1.0})
    wav = sorted((mini_esc50 / "audio").glob("*.wav"))[0]
    first = pipe.predict(wav)
    ckpt = save_checkpoint(tmp_path / "ckpt", "snn", model, tuple(train_fs.classes), feature_config,
                           encoder=encoder, normalization=_stats([train_fs]),
                           preprocess_config={"sample_rate": 22050, "duration": 1.0})
    reloaded = Pipeline.load(ckpt)
    second = reloaded.predict(wav)
    assert first.label == second.label
    np.testing.assert_allclose(first.probabilities, second.probabilities, rtol=1e-5, atol=1e-6)
    assert json.loads((Path(ckpt) / "manifest.json").read_text())["architecture"] == "snn"


def test_pipeline_batch_matches_single(featurised):
    mini, split, (train_fs, val_fs, test_fs) = featurised
    feature_config = {"kind": "logmel", "n_mels": 16, "n_fft": 256, "hop_length": 256, "win_length": 256}
    model = ANNModel(ANNConfig(input_dim=int(np.prod(train_fs.features.shape[1:])), num_classes=4,
                               hidden=(16,), dropout=0.0))
    pipe = Pipeline("ann", model, tuple(train_fs.classes), feature_config, normalization=_stats([train_fs]))
    feats = test_fs.features[:5]
    batch = pipe.predict_arrays(feats)
    single = np.stack([pipe._infer(f)[0] for f in feats])
    np.testing.assert_allclose(batch, single, rtol=1e-5, atol=1e-6)


def test_streaming_over_a_file(featurised, mini_esc50):
    mini, split, (train_fs, val_fs, test_fs) = featurised
    feature_config = {"kind": "logmel", "n_mels": 16, "n_fft": 256, "hop_length": 256, "win_length": 256}
    # windows are 0.5 s long -> 44 log-Mel frames, so build the model for that width
    win_feats = build_extractor(feature_config).extract_waveform(np.zeros(11025, np.float32))
    model = ANNModel(ANNConfig(input_dim=int(win_feats.size), num_classes=4, hidden=(16,), dropout=0.0))
    pipe = Pipeline("ann", model, tuple(train_fs.classes), feature_config,
                    normalization=_stats([train_fs]),
                    preprocess_config={"sample_rate": 22050, "duration": 1.0})
    wav = sorted((mini_esc50 / "audio").glob("*.wav"))[0]
    result = stream_file(pipe, wav, window_s=0.5, overlap=0.5)
    assert len(result.windows) >= 2
    assert 0.0 <= result.stability() <= 1.0
    label, share = result.consensus()
    assert label in train_fs.classes and 0.0 < share <= 1.0
    summary = result.summary()
    assert summary["latency"]["p95_ms"] >= 0


def test_streaming_tail_is_covered_and_labels_smoothed(featurised, mini_esc50):
    """Windows cover the signal end and the label timeline can be smoothed."""
    mini, split, (train_fs, val_fs, test_fs) = featurised
    feature_config = {"kind": "logmel", "n_mels": 16, "n_fft": 256, "hop_length": 256, "win_length": 256}
    win_feats = build_extractor(feature_config).extract_waveform(np.zeros(11025, np.float32))
    model = ANNModel(ANNConfig(input_dim=int(win_feats.size), num_classes=4, hidden=(16,), dropout=0.0))
    pipe = Pipeline("ann", model, tuple(train_fs.classes), feature_config,
                    normalization=_stats([train_fs]),
                    preprocess_config={"sample_rate": 22050, "duration": 1.0})
    wav = sorted((mini_esc50 / "audio").glob("*.wav"))[0]
    result = stream_file(pipe, wav, window_s=0.3, overlap=0.5)
    duration_s = 1.0
    assert result.windows[-1].end_s >= duration_s - 0.05  # tail analysed
    assert len(result.smoothed_labels()) == len(result.windows)
    probs = result.mean_probabilities()
    assert probs.shape[0] == len(train_fs.classes)
    np.testing.assert_allclose(probs.sum(), 1.0, rtol=1e-4)
    label, conf = result.aggregate_label(train_fs.classes)
    assert label in train_fs.classes and 0.0 < conf <= 1.0


def test_cache_fingerprint_separates_transforms():
    a = AudioClassifier(architecture="snn", encoder="delta", transform="onset_contrast")
    b = AudioClassifier(architecture="snn", encoder="delta", transform="none")
    assert a._cache_key() != b._cache_key()
    assert a._cache_key()["transform"] == "onset_contrast"


def test_with_window_selects_stretch_or_pad(featurised):
    """Long windows stretch the hop; very short ones keep geometry and pad context."""
    mini, split, (train_fs, val_fs, test_fs) = featurised
    feature_config = {"kind": "logmel", "n_mels": 16, "n_fft": 256, "hop_length": 256, "win_length": 256}
    feats = build_extractor(feature_config).extract_waveform(np.zeros(22050, np.float32))
    model = ANNModel(ANNConfig(input_dim=int(feats.size), num_classes=4, hidden=(16,), dropout=0.0))
    pipe = Pipeline("ann", model, tuple(train_fs.classes), feature_config,
                    preprocess_config={"sample_rate": 22050, "duration": 1.0})
    stretched = pipe.with_window(0.5)
    assert stretched.window_mode == "stretch"
    assert stretched.feature_config["hop_length"] < feature_config["hop_length"]
    padded = pipe.with_window(0.05)
    assert padded.window_mode == "pad"
    assert padded.feature_config["hop_length"] == feature_config["hop_length"]
    # the parent pipeline is never mutated
    assert pipe.feature_config["hop_length"] == feature_config["hop_length"]
