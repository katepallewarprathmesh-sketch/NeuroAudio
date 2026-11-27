"""Feature-space front-ends that make temporal spike coders informative.

A log-Mel frame stack is a *slowly varying* signal: consecutive frames are
highly correlated, so amplitude-only coders (``rate``, ``threshold``) see a few
loud bands and little else, and derivative coders (``delta``) produce long runs
of identical values. The transforms here compute the same, label-preserving
statistics an event camera sees — temporal contrast — without touching the audio:

``none``
    identity: the raw log-Mel/MFCC frame stack.
``onset``
    positive spectral flux, ``max(0, x[t] - x[t-1])``: emphasises attacks and
    transients (onsets, impacts, animal calls).
``contrast``
    local contrast, ``x - (x * k_t * k_f)`` with small box kernels: keeps
    modulation around each band's local level and removes the slow loudness
    envelope.
``smooth``
    causal moving average over frames: steady-state texture for sustained
    sources (rain, wind, engines).
``onset_contrast``
    the concatenation of ``onset`` and ``contrast`` along the band axis, so a
    single coder sees both transient and modulation information.

All transforms are deterministic, causal where it matters (a frame never mixes
in future audio beyond its own window) and fitted on training data only through
the encoder that consumes them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["TRANSFORMS", "list_transforms", "apply_transform", "transform_dim"]

TRANSFORMS = ("none", "onset", "contrast", "smooth", "onset_contrast")


def list_transforms() -> list[str]:
    return list(TRANSFORMS)


def _as_bct(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError(f"expected (N, C, T) or (C, T) features, got {x.shape}")
    return x


def _box_blur(x: np.ndarray, k_t: int = 5, k_f: int = 3) -> np.ndarray:
    """Separable edge-padded box blur over (T) and (C)."""
    n, c, t = x.shape
    kt, kf = max(1, k_t), max(1, k_f)
    pad_t = kt // 2
    pad_f = kf // 2
    xt = np.pad(x, ((0, 0), (0, 0), (pad_t, pad_t)), mode="edge")
    csum = np.cumsum(xt, axis=2)
    csum = np.concatenate([np.zeros((n, c, 1), np.float32), csum], axis=2)
    xt = (csum[:, :, kt:] - csum[:, :, :-kt]) / kt
    xf = np.pad(xt, ((0, 0), (pad_f, pad_f), (0, 0)), mode="edge")
    csum = np.cumsum(xf, axis=1)
    csum = np.concatenate([np.zeros((n, 1, t), np.float32), csum], axis=1)
    return (csum[:, kf:, :] - csum[:, :-kf, :]) / kf


def _onset(x: np.ndarray) -> np.ndarray:
    diff = np.diff(x, axis=2, prepend=x[:, :, :1])
    return np.maximum(diff, 0.0)


def _contrast(x: np.ndarray) -> np.ndarray:
    return x - _box_blur(x)


def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    return _box_blur(x, k_t=k, k_f=1)


def apply_transform(features: np.ndarray, name: str = "onset_contrast") -> np.ndarray:
    """Apply a named front-end; returns a new ``(N, C', T)`` array."""
    x = _as_bct(features)
    if name in ("none", None, ""):
        return x
    if name == "onset":
        return _onset(x)
    if name == "contrast":
        return _contrast(x)
    if name == "smooth":
        return _smooth(x)
    if name == "onset_contrast":
        return np.concatenate([_onset(x), _contrast(x)], axis=1)
    raise ValueError(f"unknown transform {name!r}; available: {', '.join(TRANSFORMS)}")


def transform_dim(channels: int, name: str = "onset_contrast") -> int:
    """Number of bands a transform produces for ``channels`` input bands."""
    if name == "onset_contrast":
        return 2 * channels
    if name in TRANSFORMS:
        return channels
    raise ValueError(f"unknown transform {name!r}")


def describe(name: str) -> dict[str, Any]:
    """Small metadata record used by the CLI and the run manifest."""
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}")
    return {"transform": name, "available": list(TRANSFORMS)}
