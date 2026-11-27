"""Spectrogram images for pretrained vision encoders.

A log-Mel frame stack is turned into a 3-channel image where the channels carry
temporal structure (level, first difference, second difference) instead of a
grey image replicated three times. That single choice is what lets an
ImageNet-pretrained network see onsets and modulation as "edges", and it is why
a frozen trunk already separates ESC-50 classes far better than a from-scratch
MLP.

Augmentation is deliberately audio-shaped: time roll, gain, and time/frequency
masking. Nothing that flips the spectrogram in time (which would reverse
causality) or in frequency (which would invert pitch).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["SpectrogramImage", "to_images", "augment"]


@dataclass(frozen=True)
class SpectrogramImage:
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 220
    size: int = 224
    channels: str = "delta"  # "delta" | "grey"
    mean: float = -4.5
    std: float = 4.2

    def as_extractor_config(self) -> dict:
        return {
            "kind": "logmel",
            "n_mels": self.n_mels,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "win_length": self.n_fft,
        }


def _delta(x: np.ndarray, order: int = 1) -> np.ndarray:
    out = x
    for _ in range(order):
        out = np.diff(out, axis=1, prepend=out[:, :1])
    return out


def to_images(features: np.ndarray, cfg: SpectrogramImage = SpectrogramImage()) -> torch.Tensor:
    """``(N, mels, frames)`` log-Mel -> ``(N, 3, size, size)`` image tensor."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    # per-clip standardisation: removes loudness/recording gain
    x = (x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-5)
    if cfg.channels == "grey":
        planes = np.repeat(x[:, None], 3, axis=1)
    else:
        planes = np.stack([x, _delta(x, 1), _delta(x, 2)], axis=1)
    t = torch.from_numpy(np.ascontiguousarray(planes))
    if t.shape[-1] != cfg.size or t.shape[-2] != cfg.size:
        t = F.interpolate(t, size=(cfg.size, cfg.size), mode="bilinear", align_corners=False)
    return t


def augment(images: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Audio-shaped augmentation: time roll, gain jitter, time/frequency masking."""
    g = generator
    n = images.shape[0]
    out = images.clone()
    rolls = torch.randint(-images.shape[-1] // 8, images.shape[-1] // 8, (n,), generator=g)
    for i, shift in enumerate(rolls.tolist()):
        out[i] = torch.roll(out[i], shifts=shift, dims=2)
    gain = 1.0 + 0.2 * torch.randn(n, 1, 1, 1, generator=g)
    out = out * gain
    size = images.shape[-1]
    for i in range(n):
        if torch.rand(1, generator=g).item() < 0.5:  # time mask
            w = int(torch.randint(size // 20, size // 6, (1,), generator=g).item())
            s = int(torch.randint(0, size - w, (1,), generator=g).item())
            out[i, :, :, s : s + w] = 0.0
        if torch.rand(1, generator=g).item() < 0.5:  # frequency mask
            h = int(torch.randint(size // 20, size // 6, (1,), generator=g).item())
            s = int(torch.randint(0, size - h, (1,), generator=g).item())
            out[i, :, s : s + h, :] = 0.0
    return out
