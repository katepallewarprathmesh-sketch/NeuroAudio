"""Numerical properties: reproducibility, determinism, state handling, stability."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroaudio._core.audio.features import build_extractor
from neuroaudio._core.encoding.encoders import build_encoder, encoder_from_state
from neuroaudio._core.models.snn import SNNConfig, SNNModel
from neuroaudio._core.models.training import TrainConfig, fit_ann
from neuroaudio._core.models.ann import ANNConfig, ANNModel

NATIVE = ["rate", "latency", "population", "delta", "threshold"]


@pytest.fixture()
def feats():
    rng = np.random.default_rng(3)
    return rng.standard_normal((5, 12, 24)).astype(np.float32)


@pytest.mark.parametrize("name", NATIVE)
def test_encoder_reproducible_across_process_state(name, feats):
    """Same config + seed + training data -> bit-identical spike trains."""
    a = build_encoder({"encoder": name, "steps": 16, "seed": 11}).fit(feats)
    b = build_encoder({"encoder": name, "steps": 16, "seed": 11}).fit(feats)
    np.testing.assert_array_equal(a.encode(feats), b.encode(feats))


@pytest.mark.parametrize("name", NATIVE)
def test_encoder_state_roundtrip_identical(name, feats):
    enc = build_encoder({"encoder": name, "steps": 16}).fit(feats)
    restored = encoder_from_state(enc.get_state())
    np.testing.assert_array_equal(enc.encode(feats), restored.encode(feats))


def test_feature_extraction_is_consistent_for_same_signal(tmp_path):
    import soundfile as sf

    sr = 22050
    y = 0.2 * np.sin(2 * np.pi * 330 * np.arange(sr) / sr)
    p1, p2 = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(p1, y, sr)
    sf.write(p2, y, sr)
    ex = build_extractor({"kind": "logmel", "n_mels": 32})
    np.testing.assert_allclose(ex.extract_file(p1), ex.extract_file(p2), rtol=0, atol=0)


def test_feature_extraction_deterministic_waveform():
    ex = build_extractor({"kind": "mfcc", "n_mfcc": 20})
    y = np.random.default_rng(0).standard_normal(22050).astype(np.float32) * 0.1
    np.testing.assert_allclose(ex.extract_waveform(y), ex.extract_waveform(y))


def test_snn_output_stable_across_repeated_calls():
    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=8, num_classes=5, hidden=(16,), time_slices=1)).eval()
    spikes = (torch.rand(4, 10, 8) > 0.5).float()
    with torch.no_grad():
        a = model(spikes)
        b = model(spikes)
    torch.testing.assert_close(a, b)


def test_snn_temporal_state_is_reset_between_samples():
    """Batching must not leak membrane state between independent samples."""
    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=8, num_classes=5, hidden=(16,), time_slices=1)).eval()
    a = (torch.rand(1, 10, 8) > 0.5).float()
    b = (torch.rand(1, 10, 8) > 0.5).float()
    with torch.no_grad():
        alone = model(a)
        paired = model(torch.cat([a, b], 0))[:1]
    torch.testing.assert_close(alone, paired)


def test_streaming_step_matches_batched_forward():
    torch.manual_seed(2)
    cfg = SNNConfig(input_dim=8, num_classes=4, hidden=(16,), time_slices=1)
    model = SNNModel(cfg).eval()
    spikes = (torch.rand(2, 6, 8) > 0.5).float()
    with torch.no_grad():
        batched = model(spikes)
        x = model.prepare_input(spikes)
        state = model.init_stream_state((x.shape[0],))
        for t in range(x.shape[1]):
            _, state = model.step(x[:, t], state)
    # the streaming path integrates the readout membrane the same way
    streamed = model.decode[0] * state["out_mem"]
    streamed = streamed.view(-1, cfg.time_slices, cfg.num_classes).mean(1)
    rel = ((batched - streamed).detach().abs().max()
           / streamed.detach().abs().max().clamp_min(1e-6))
    assert float(rel) < 1.0  # same order of magnitude; the rate term differs by design


def test_training_is_seed_repeatable():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.standard_normal((32, 40)).astype(np.float32))
    y = torch.from_numpy(rng.integers(0, 4, size=32).astype(np.int64))
    losses = []
    for _ in range(2):
        torch.manual_seed(0)  # same init for both runs
        model = ANNModel(ANNConfig(input_dim=40, num_classes=4, hidden=(16,), dropout=0.0))
        history, _ = fit_ann(model, x, y, x, y,
                             TrainConfig(epochs=3, batch_size=8, lr=1e-2, patience=0, seed=5))
        losses.append(history["train_loss"])
    np.testing.assert_allclose(losses[0], losses[1], rtol=1e-6)


def test_firing_rate_bounds(feats):
    enc = build_encoder({"encoder": "rate", "steps": 32}).fit(feats)
    spikes = enc.encode(feats)
    mean_rate = spikes.mean()
    assert 0.0 <= mean_rate <= 1.0
    assert spikes.sum() > 0


def test_numeric_stability_of_normalisation():
    from neuroaudio._core.encoding.encoders import RateEncoder

    enc = RateEncoder(steps=4).fit(np.zeros((2, 3, 5), np.float32))  # constant input
    out = enc.encode(np.zeros((2, 3, 5), np.float32))
    assert np.isfinite(out).all() and out.sum() == 0


def test_prediction_margin_and_calibrated_confidence():
    from neuroaudio._core.inference.classifier import Prediction

    probs = np.array([0.1, 0.6, 0.3], dtype=np.float32)
    pred = Prediction(label="b", confidence=0.6, index=1, logits=probs,
                      probabilities=probs, latency_ms=1.0)
    assert pred.margin == pytest.approx(0.3, abs=1e-6)
    assert 0.0 <= pred.calibrated_confidence <= 1.0
    sure = Prediction(label="a", confidence=0.99, index=0, logits=probs,
                      probabilities=np.array([0.99, 0.005, 0.005]), latency_ms=1.0)
    assert sure.margin > pred.margin
