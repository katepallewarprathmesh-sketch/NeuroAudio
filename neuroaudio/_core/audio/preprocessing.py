"""Audio preprocessing (spec §4.2).

Operations: sample-rate normalisation, mono conversion, amplitude
normalisation, fixed-duration segmentation with padding/truncation, and input
validation. Every operation is configurable through :class:`PreprocessConfig`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

__all__ = ["PreprocessConfig", "preprocess", "load_audio", "AudioValidationError"]


class AudioValidationError(ValueError):
    """Raised when an input file cannot be interpreted as audio."""


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for the preprocessing pipeline.

    Defaults match ESC-50 practice: 22.05 kHz mono, 5 s clips, peak
    normalisation (the dataset is already scaled the same way in practice).
    """

    sample_rate: int = 22050
    duration: float = 5.0
    mono: bool = True
    normalize: str = "peak"  # "peak" | "rms" | "none"
    target_peak: float = 0.95
    pad_mode: str = "constant"  # numpy pad mode for short clips

    def as_dict(self) -> dict:
        return asdict(self)


def _to_mono(y: np.ndarray, mono: bool = True) -> np.ndarray:
    """Downmix (channels, samples) / (samples, channels) input to mono."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        return y
    if y.ndim != 2:
        return y.reshape(-1)
    # librosa and soundfile disagree on channel order: average the short axis.
    axis = 0 if y.shape[0] <= y.shape[1] else 1
    return y.mean(axis=axis, dtype=np.float32) if mono else y


def load_audio(path: str | Path, cfg: PreprocessConfig | None = None) -> np.ndarray:
    """Read any supported audio file into a float32 mono array at ``cfg.sample_rate``.

    Stereo and multi-channel files are downmixed, resampling is done by librosa,
    and any failure (corrupt file, unsupported codec, NaN samples) raises
    :class:`AudioValidationError` instead of leaking a decoder-specific error.
    """
    cfg = cfg or PreprocessConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        import librosa

        y, _ = librosa.load(str(path), sr=cfg.sample_rate, mono=cfg.mono, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        raise AudioValidationError(f"Could not decode {path}: {exc}") from exc
    y = _to_mono(y, mono=cfg.mono)
    if y.size == 0:
        raise AudioValidationError(f"{path} decoded to zero samples.")
    if not np.all(np.isfinite(y)):
        raise AudioValidationError(f"{path} contains NaN/Inf samples.")
    return y


def preprocess(
    file_path: str | Path,
    sample_rate: int = 22050,
    duration: float = 5.0,
    *,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Load ``file_path`` and return a fixed-length waveform.

    Example
    -------
    >>> audio = preprocess("sample.wav", sample_rate=22050, duration=5.0)
    >>> audio.shape
    (110250,)
    """
    if config is not None:
        cfg = config
    else:
        cfg = PreprocessConfig(sample_rate=sample_rate, duration=duration)
    if cfg.duration <= 0 or cfg.sample_rate <= 0:
        raise ValueError("sample_rate and duration must be positive.")

    y = load_audio(file_path, cfg)
    n = int(round(cfg.sample_rate * cfg.duration))
    if y.shape[0] < n:
        pad = n - y.shape[0]
        y = np.pad(y, (0, pad), mode=cfg.pad_mode)
    else:
        y = y[:n]
    return normalize_amplitude(y, cfg)


def normalize_amplitude(y: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if cfg.normalize == "none":
        return y.astype(np.float32)
    if cfg.normalize == "peak":
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak < 1e-9:
            return y.astype(np.float32)
        return (y * (cfg.target_peak / peak)).astype(np.float32)
    if cfg.normalize == "rms":
        rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0
        if rms < 1e-9:
            return y.astype(np.float32)
        return (y * (cfg.target_peak / rms)).astype(np.float32)
    raise ValueError(f"Unknown normalize mode: {cfg.normalize!r}")
