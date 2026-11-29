"""Input spike dropout behaves as a data augmentation, not a model change."""

from __future__ import annotations

import torch

from neuroaudio._core.models.training import TrainConfig, _drop_spikes


def test_dropout_keeps_only_zeros_and_ones():
    x = torch.ones(4, 16, 32)
    y = _drop_spikes(x, 0.5, torch.Generator().manual_seed(0))
    assert torch.equal(y, y.round())
    assert set(y.unique().tolist()) <= {0.0, 1.0}


def test_dropout_removes_roughly_the_requested_fraction():
    x = torch.ones(64, 100, 128)
    y = _drop_spikes(x, 0.2, torch.Generator().manual_seed(0))
    dropped = 1.0 - float(y.mean())
    assert abs(dropped - 0.2) < 0.01


def test_rate_zero_is_the_identity():
    x = torch.randint(0, 2, (8, 10, 10)).float()
    assert torch.equal(_drop_spikes(x, 0.0), x)


def test_each_epoch_sees_a_different_raster():
    x = torch.ones(8, 20, 32)
    a = _drop_spikes(x, 0.3, torch.Generator().manual_seed(1))
    b = _drop_spikes(x, 0.3, torch.Generator().manual_seed(2))
    assert not torch.equal(a, b)


def test_dropout_is_off_by_default():
    assert TrainConfig().spike_dropout == 0.0
