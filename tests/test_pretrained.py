"""Spectrogram imaging, augmentation, the pretrained trunk and the spiking head."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroaudio._core.audio.spectrogram import SpectrogramImage, augment, to_images
from neuroaudio._core.models.hybrid import SpikingHead, SpikingHeadConfig, grid_to_steps
from neuroaudio._core.models.pretrained import ResNetEncoder, resnet18_encoder


def _features(n=4, mels=128, frames=64):
    rng = np.random.default_rng(0)
    return rng.standard_normal((n, mels, frames)).astype(np.float32)


def test_spectrogram_image_shape_and_channels():
    img = SpectrogramImage(size=64, n_mels=32, n_fft=256, hop_length=128)
    x = to_images(_features(mels=32, frames=40), img)
    assert x.shape == (4, 3, 64, 64)
    # channel 0 level, channel 1 first difference, channel 2 second difference
    assert not torch.allclose(x[:, 0], x[:, 1])


def test_grey_channel_mode():
    img = SpectrogramImage(size=32, channels="grey")
    x = to_images(_features(mels=16, frames=20), img)
    assert x.shape == (4, 3, 32, 32)
    assert torch.allclose(x[:, 0], x[:, 1]) and torch.allclose(x[:, 0], x[:, 2])


def test_per_clip_standardisation_removes_gain():
    img = SpectrogramImage(size=32, n_mels=16)
    x = to_images(_features(mels=16, frames=20), img)
    loud = to_images(_features(mels=16, frames=20) * 3.0 + 5.0, img)
    assert torch.allclose(x, loud, atol=1e-4)


def test_augmentation_is_deterministic_per_generator_and_preserves_shape():
    img = SpectrogramImage(size=32, n_mels=16)
    x = to_images(_features(mels=16, frames=20), img)
    a = augment(x, torch.Generator().manual_seed(1))
    b = augment(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape
    assert torch.equal(a, b)


def test_trunk_shapes_without_download():
    model = ResNetEncoder(num_classes=5, pretrained=False)
    x = torch.zeros(2, 3, 64, 64)
    grid = model.feature_grid(x)
    assert grid.shape[0] == 2 and grid.shape[1] == 512
    assert model.features(x).shape == (2, 512)
    assert model(x).shape == (2, 5)


def test_grid_to_steps_is_time_major_and_complete():
    grid = torch.arange(2 * 512 * 7 * 7, dtype=torch.float32).reshape(2, 512, 7, 7)
    steps = grid_to_steps(grid)
    assert steps.shape == (2, 49, 512)
    # first step equals the top-left spatial position
    assert torch.allclose(steps[0, 0], grid[0, :, 0, 0])
    assert torch.allclose(steps[0, 7], grid[0, :, 1, 0])


def test_spiking_head_forward_and_shape():
    head = SpikingHead(SpikingHeadConfig(input_dim=32, hidden=16, num_classes=6, steps=9))
    out = head(torch.randn(4, 9, 32))
    assert out.shape == (4, 6)
    assert torch.isfinite(out).all()


def test_spiking_head_training_learns_a_separable_problem():
    torch.manual_seed(0)
    n, steps, dim, classes = 128, 6, 16, 3
    x = torch.randn(n, steps, dim)
    signal = x[:, :, 0].mean(dim=1)  # class carried by the level of band 0
    y = torch.bucketize(signal, torch.tensor([-0.25, 0.25]))  # balanced-ish 3-way split
    head = SpikingHead(SpikingHeadConfig(input_dim=dim, hidden=32, num_classes=classes, steps=steps))
    head.train()  # dropout must be active during fitting
    head.fit_head(x, y, x, y, epochs=40, lr=5e-3, batch_size=32, seed=0)
    head.eval()
    with torch.no_grad():
        acc = float((head(x).argmax(1) == y).float().mean())
    assert acc > 0.5, f"head failed to learn a separable signal (acc={acc})"


def test_head_config_and_encoder_are_json_friendly():
    cfg = SpikingHeadConfig(input_dim=8, hidden=4, num_classes=3, steps=5)
    assert set(cfg.as_dict()) >= {"input_dim", "hidden", "num_classes", "steps"}
    assert resnet18_encoder(num_classes=3, pretrained=False).fc.out_features == 3


def test_cnn14_architecture_without_download():
    from neuroaudio._core.models.cnn14 import Cnn14Encoder, mel_filterbank

    fb = mel_filterbank(sr=32000, n_fft=1024, n_mels=64)
    assert fb.shape == (513, 64)
    assert torch.all(fb >= 0)

    model = Cnn14Encoder(num_classes=7, pretrained=False)
    logmel = torch.randn(2, 64, 240) - 5.0
    grid = model.feature_grid(logmel)
    assert grid.shape[0] == 2 and grid.shape[1] == 2048
    assert model.features(logmel).shape == (2, 2048)
    assert model(logmel).shape == (2, 7)


def test_cnn14_block_pooling_matches_temporal_axis():
    """Six 2x poolings: the frame axis must stay >= 1 for a 5 s clip."""
    from neuroaudio._core.models.cnn14 import Cnn14Encoder

    model = Cnn14Encoder(num_classes=3, pretrained=False)
    grid = model.feature_grid(torch.randn(1, 64, 501) - 5.0)  # 5 s at 32 kHz
    assert grid.shape[2] >= 1 and grid.shape[3] >= 1
