"""Preprocessing and feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from neuroaudio._core.audio.features import build_extractor
from neuroaudio._core.audio.preprocessing import (
    AudioValidationError,
    PreprocessConfig,
    load_audio,
    preprocess,
)


@pytest.fixture()
def wav(tmp_path):
    import soundfile as sf

    sr, dur = 22050, 3.0
    y = 0.3 * np.sin(2 * np.pi * 440 * np.arange(int(sr * dur)) / sr)
    path = tmp_path / "tone.wav"
    sf.write(path, y, sr)
    return path


def test_preprocess_shape_and_scale(wav):
    y = preprocess(wav, sample_rate=22050, duration=5.0)
    assert y.shape == (110250,)
    assert np.max(np.abs(y)) <= 0.951


def test_padding_short_clip(wav):
    cfg = PreprocessConfig(duration=6.0)
    y = preprocess(wav, config=cfg)
    assert y.shape == (132300,)


def test_truncation_long_clip(tmp_path):
    import soundfile as sf

    sr = 22050
    path = tmp_path / "long.wav"
    sf.write(path, np.random.default_rng(0).standard_normal(sr * 8) * 0.1, sr)
    y = preprocess(path, sample_rate=sr, duration=5.0)
    assert y.shape == (sr * 5,)


def test_invalid_file_raises(tmp_path):
    bad = tmp_path / "not_audio.wav"
    bad.write_text("hello")
    with pytest.raises(AudioValidationError):
        load_audio(bad)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "nope.wav")


def test_logmel_and_mfcc_shapes(wav):
    mel = build_extractor({"kind": "logmel", "n_mels": 64})
    mfcc = build_extractor({"kind": "mfcc", "n_mfcc": 40})
    f1 = mel.extract_file(wav)
    f2 = mfcc.extract_file(wav)
    assert f1.shape[0] == 64 and f1.shape[1] == 216
    assert f2.shape[0] == 40 and f2.shape[1] == 216
    assert np.isfinite(f1).all() and np.isfinite(f2).all()


def test_feature_determinism(wav):
    ex = build_extractor({"kind": "logmel"})
    np.testing.assert_allclose(ex.extract_file(wav), ex.extract_file(wav))


def test_feature_config_hash_changes_with_params():
    from neuroaudio._core.data.loader import _config_hash

    assert _config_hash({"kind": "logmel"}) != _config_hash({"kind": "logmel", "n_mels": 32})


def test_stereo_is_downmixed(tmp_path):
    import soundfile as sf

    sr = 22050
    t = np.arange(sr) / sr
    left = 0.3 * np.sin(2 * np.pi * 440 * t)
    right = 0.3 * np.sin(2 * np.pi * 880 * t)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1).astype(np.float32), sr)
    y = load_audio(path)
    assert y.ndim == 1 and y.shape == (sr,)


def test_resampling_from_44k(tmp_path):
    import soundfile as sf

    sr = 44100
    y = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    path = tmp_path / "hires.wav"
    sf.write(path, y.astype(np.float32), sr)
    out = preprocess(path, sample_rate=22050, duration=1.0)
    assert out.shape == (22050,)


def test_silence_is_finite_after_normalisation(tmp_path):
    import soundfile as sf

    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(22050, np.float32), 22050)
    y = preprocess(path)
    assert np.isfinite(y).all() and np.abs(y).max() == 0.0
