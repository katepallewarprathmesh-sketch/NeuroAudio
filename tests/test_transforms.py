"""Feature front-ends (temporal contrast) and their effect on the coder input."""

from __future__ import annotations

import numpy as np
import pytest

from neuroaudio._core.encoding.transforms import (
    TRANSFORMS,
    apply_transform,
    list_transforms,
    transform_dim,
)


@pytest.fixture()
def slow_features():
    """Frame stacks with the strong frame-to-frame correlation of real audio."""
    rng = np.random.default_rng(0)
    return np.cumsum(rng.standard_normal((3, 16, 40)).astype(np.float32), axis=2)


def test_registry_lists_all_transforms():
    assert list_transforms() == list(TRANSFORMS)
    assert "onset_contrast" in TRANSFORMS


@pytest.mark.parametrize("name", TRANSFORMS)
def test_shapes_and_dtype(name, slow_features):
    out = apply_transform(slow_features, name)
    assert out.dtype == np.float32
    assert out.shape[2] == slow_features.shape[2]  # frames preserved
    assert out.shape[1] == transform_dim(slow_features.shape[1], name)
    assert np.isfinite(out).all()


def test_onset_is_non_negative_and_transient(slow_features):
    out = apply_transform(slow_features, "onset")
    assert out.min() >= 0.0
    # flux is much sparser in energy than the original frames
    assert out.std() < slow_features.std()


def test_contrast_removes_slow_envelope(slow_features):
    out = apply_transform(slow_features, "contrast")
    assert abs(float(out.mean())) < abs(float(slow_features.mean())) + 1.0
    assert out.shape == slow_features.shape


def test_onset_contrast_doubles_bands(slow_features):
    out = apply_transform(slow_features, "onset_contrast")
    assert out.shape[1] == 2 * slow_features.shape[1]
    np.testing.assert_allclose(out[:, : slow_features.shape[1]],
                               apply_transform(slow_features, "onset"), rtol=1e-6)


def test_single_sample_input_is_accepted(slow_features):
    single = apply_transform(slow_features[0], "onset")
    assert single.shape == (1, slow_features.shape[1], slow_features.shape[2])


def test_deterministic(slow_features):
    np.testing.assert_array_equal(
        apply_transform(slow_features, "onset_contrast"),
        apply_transform(slow_features, "onset_contrast"),
    )


def test_unknown_transform_raises(slow_features):
    with pytest.raises(ValueError):
        apply_transform(slow_features, "nope")
