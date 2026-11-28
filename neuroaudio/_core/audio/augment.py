"""Feature-space augmentation for event-coded audio.

A spiking network on a CPU budget sees 1 200 training clips, and the encoder has
already fixed the receptive field, so augmentation has to happen **before**
encoding, in the feature map. Everything here is label preserving and
audio-shaped:

* ``time_roll``     wrap frames (a sound is the same sound shifted in time);
* ``gain``          additive shift in log-mel (recording level);
* ``band_shift``    move the whole stack by a few bands (pitch/tuning drift);
* ``spec_mask``     zero a band or a time span (SpecAugment, no label change);
* ``mixup``         convex combination of two clips and their labels.

All functions take ``(channels, frames)`` or ``(N, channels, frames)`` arrays and
return new arrays; the input is never modified.
"""

from __future__ import annotations

import numpy as np

__all__ = ["time_roll", "gain", "band_shift", "spec_mask", "augment", "mixup"]


def _as_bct(x: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(x)
    if arr.ndim == 2:
        return arr[None], True
    if arr.ndim != 3:
        raise ValueError(f"expected (C, T) or (N, C, T), got {arr.shape}")
    return arr, False


def _restore(arr: np.ndarray, squeezed: bool) -> np.ndarray:
    return arr[0] if squeezed else arr


def time_roll(x: np.ndarray, max_shift: int = 20, rng: np.random.Generator | None = None) -> np.ndarray:
    """Circular shift along the frame axis."""
    rng = rng or np.random.default_rng()
    arr, squeezed = _as_bct(x)
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        shift = int(rng.integers(-max_shift, max_shift + 1))
        out[i] = np.roll(arr[i], shift, axis=1)
    return _restore(out, squeezed)


def gain(x: np.ndarray, max_db: float = 4.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Constant offset in log-mel units (a level change, not a shape change)."""
    rng = rng or np.random.default_rng()
    arr, squeezed = _as_bct(x)
    offsets = rng.uniform(-max_db, max_db, size=(arr.shape[0], 1, 1)).astype(np.float32)
    return _restore(arr.astype(np.float32) + offsets, squeezed)


def band_shift(x: np.ndarray, max_bands: int = 3, rng: np.random.Generator | None = None) -> np.ndarray:
    """Shift the whole stack up/down a few bands, filling with the edge band."""
    rng = rng or np.random.default_rng()
    arr, squeezed = _as_bct(x)
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        shift = int(rng.integers(-max_bands, max_bands + 1))
        out[i] = np.roll(arr[i], shift, axis=0)
        if shift > 0:
            out[i, :shift] = arr[i, :1]
        elif shift < 0:
            out[i, shift:] = arr[i, -1:]
    return _restore(out, squeezed)


def spec_mask(
    x: np.ndarray,
    max_bands: int = 6,
    max_frames: int = 24,
    n_masks: int = 2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """SpecAugment-style band/frame masking."""
    rng = rng or np.random.default_rng()
    arr, squeezed = _as_bct(x)
    out = arr.astype(np.float32).copy()
    for i in range(out.shape[0]):
        for _ in range(n_masks):
            w = int(rng.integers(1, max_bands + 1))
            b = int(rng.integers(0, max(1, out.shape[1] - w)))
            out[i, b : b + w, :] = 0.0
            w = int(rng.integers(1, max_frames + 1))
            f = int(rng.integers(0, max(1, out.shape[2] - w)))
            out[i, :, f : f + w] = 0.0
    return _restore(out, squeezed)


def augment(
    x: np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    max_shift: int = 20,
    max_db: float = 4.0,
    max_bands: int = 3,
) -> np.ndarray:
    """Apply roll + gain + band shift + masking in one call."""
    rng = rng or np.random.default_rng()
    out = time_roll(x, max_shift, rng)
    out = gain(out, max_db, rng)
    out = band_shift(out, max_bands, rng)
    return spec_mask(out, rng=rng).astype(np.float32, copy=False)


def mixup(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Convex mix of a batch with a shuffled copy of itself.

    Returns ``(mixed_x, y_a, y_b, lam)`` so the training loop can compute
    ``lam * CE(f(x), y_a) + (1 - lam) * CE(f(x), y_b)``.
    """
    rng = rng or np.random.default_rng()
    arr, squeezed = _as_bct(x)
    if squeezed:
        raise ValueError("mixup needs a batch")
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    idx = rng.permutation(arr.shape[0])
    mixed = (lam * arr + (1.0 - lam) * arr[idx]).astype(np.float32)
    return mixed, np.asarray(y), np.asarray(y)[idx], lam
