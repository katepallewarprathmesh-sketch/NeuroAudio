"""Feature-space augmentation: label-preserving, shape-preserving, deterministic."""

from __future__ import annotations

import numpy as np

from neuroaudio._core.audio.augment import augment, band_shift, gain, mixup, spec_mask, time_roll


def _feat(n=4, c=32, t=120):
    rng = np.random.default_rng(0)
    return rng.standard_normal((n, c, t)).astype(np.float32)


def test_each_transform_preserves_shape_and_input():
    x = _feat()
    before = x.copy()
    for fn in (time_roll, gain, band_shift, spec_mask, augment):
        out = fn(x, rng=np.random.default_rng(1))
        assert out.shape == x.shape
        assert out.dtype == np.float32
    np.testing.assert_array_equal(x, before)  # never mutated in place


def test_single_clip_is_accepted():
    x = _feat(n=1)[0]
    for fn in (time_roll, gain, band_shift, spec_mask):
        assert fn(x, rng=np.random.default_rng(2)).shape == x.shape


def test_gain_only_shifts_the_mean():
    x = _feat()
    out = gain(x, max_db=3.0, rng=np.random.default_rng(0))
    np.testing.assert_allclose(out.std(axis=(1, 2)), x.std(axis=(1, 2)), rtol=1e-5)


def test_time_roll_is_a_permutation_of_frames():
    x = _feat(n=1)
    out = time_roll(x, max_shift=10, rng=np.random.default_rng(3))
    np.testing.assert_allclose(np.sort(out[0], axis=1), np.sort(x[0], axis=1), rtol=1e-6)


def test_spec_mask_zeroes_but_keeps_energy_elsewhere():
    x = _feat(n=2)
    out = spec_mask(x, rng=np.random.default_rng(4))
    assert (out == 0).any()
    assert (out != 0).any()


def test_augment_is_deterministic_given_a_generator():
    x = _feat()
    a = augment(x, np.random.default_rng(7))
    b = augment(x, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_mixup_returns_permutation_and_lambda():
    x = _feat(n=8)
    y = np.arange(8)
    mixed, ya, yb, lam = mixup(x, y, alpha=0.4, rng=np.random.default_rng(0))
    assert mixed.shape == x.shape and 0.0 <= lam <= 1.0
    np.testing.assert_array_equal(ya, y)
    assert not np.array_equal(ya, yb)
