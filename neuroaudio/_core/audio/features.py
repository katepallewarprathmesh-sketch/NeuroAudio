"""Feature extraction (spec §4.3): log-Mel spectrogram and MFCC.

Both extractors share a common interface, so the ANN/SNN experiments can swap
representations without touching model code:

    extractor = build_extractor({"kind": "logmel", "n_mels": 64, ...})
    feats = extractor.extract_file("clip.wav")        # (channels, frames) float32
    vecs  = extractor.flatten(feats)                  # for flat ANN input

The default representation used for the primary ANN/SNN comparison is a
log-Mel spectrogram with 64 Mel bands and a 512-sample FFT at 22.05 kHz:
1024 Hz frequency resolution, ~23 ms hop, 86 frames per 5 s clip.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .preprocessing import PreprocessConfig, load_audio, normalize_amplitude

__all__ = ["FeatureConfig", "MelFeatureExtractor", "MFCCFeatureExtractor", "build_extractor"]


@dataclass(frozen=True)
class FeatureConfig:
    kind: str = "logmel"  # "logmel" | "mfcc"
    n_mels: int = 64
    n_mfcc: int = 40
    n_fft: int = 512
    hop_length: int = 512
    win_length: int = 512
    fmin: float = 20.0
    fmax: float | None = None  # None -> sr/2
    sample_rate: int = 22050
    duration: float = 5.0
    norm: str = "peak"

    def as_dict(self) -> dict:
        return asdict(self)


class _BaseExtractor:
    layout = "tsc"  # (channels=features, frames)

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg

    def config_dict(self) -> dict:
        return self.cfg.as_dict()

    # -- io ---------------------------------------------------------------
    def extract_file(self, path: str | Path, validate: bool = True) -> np.ndarray:
        pre = PreprocessConfig(
            sample_rate=self.cfg.sample_rate,
            duration=self.cfg.duration,
            normalize=self.cfg.norm,
        )
        y = load_audio(path, pre)
        n = int(round(pre.sample_rate * pre.duration))
        if y.shape[0] < n:
            y = np.pad(y, (0, n - y.shape[0]))
        else:
            y = y[:n]
        y = normalize_amplitude(y, pre)
        return self.extract_waveform(y)

    def extract_waveform(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def flatten(self, feats: np.ndarray) -> np.ndarray:
        return feats.reshape(-1)


class MelFeatureExtractor(_BaseExtractor):
    """Log-Mel spectrogram in dB (power) units."""

    def extract_waveform(self, y: np.ndarray) -> np.ndarray:
        import librosa

        cfg = self.cfg
        S = librosa.feature.melspectrogram(
            y=np.asarray(y, np.float32),
            sr=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_mels=cfg.n_mels,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
            power=2.0,
            center=True,
        )
        logS = librosa.power_to_db(S, ref=1.0, top_db=80.0)
        return logS.astype(np.float32)


class MFCCFeatureExtractor(_BaseExtractor):
    """MFCCs (including the 0th coefficient)."""

    def extract_waveform(self, y: np.ndarray) -> np.ndarray:
        import librosa

        cfg = self.cfg
        mfcc = librosa.feature.mfcc(
            y=np.asarray(y, np.float32),
            sr=cfg.sample_rate,
            n_mfcc=cfg.n_mfcc,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_mels=cfg.n_mels,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
        )
        return mfcc.astype(np.float32)


def build_extractor(config: FeatureConfig | dict[str, Any]) -> _BaseExtractor:
    if isinstance(config, _BaseExtractor):
        return config
    cfg = config if isinstance(config, FeatureConfig) else FeatureConfig(**dict(config))
    if cfg.kind == "logmel":
        return MelFeatureExtractor(cfg)
    if cfg.kind == "mfcc":
        return MFCCFeatureExtractor(cfg)
    raise ValueError(f"Unknown feature kind {cfg.kind!r}; expected 'logmel' or 'mfcc'.")


def default_feature_config(kind: str = "logmel") -> FeatureConfig:
    return FeatureConfig(kind=kind)
