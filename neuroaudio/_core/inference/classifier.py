"""Unified inference interface (spec §4.7).

    classifier = AudioClassifier.load("runs/snn_latency")
    prediction = classifier.predict("sample.wav")
    print(prediction.label, prediction.confidence)

A checkpoint directory contains ``manifest.json`` (configs, classes, metrics)
and ``model.pt`` (weights + fitted encoder state). The classifier hides
preprocessing, feature extraction, spike encoding and execution.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..audio.features import build_extractor
from ..audio.preprocessing import PreprocessConfig, load_audio, normalize_amplitude
from ..encoding.encoders import SpikeEncoder, encoder_from_state, spike_statistics
from ..models.ann import ANNConfig, ANNModel
from ..models.snn import SNNConfig, SNNModel

__all__ = ["Prediction", "Pipeline", "save_checkpoint"]


@dataclass
class Prediction:
    label: str
    confidence: float
    index: int
    logits: np.ndarray
    probabilities: np.ndarray
    latency_ms: float
    spike_metrics: dict[str, float] = field(default_factory=dict)

    def top_k(self, k: int = 5, classes: tuple[str, ...] | None = None) -> list[tuple[str, float]]:
        probs = self.probabilities
        order = np.argsort(probs)[::-1][:k]
        names = classes or tuple(str(i) for i in range(len(probs)))
        return [(names[i], float(probs[i])) for i in order]


class Pipeline:
    """Trained ANN or SNN inference pipeline (internal engine).

    The public façade is :class:`neuroaudio.AudioClassifier`, which adds
    training and evaluation on top of this object."""

    def __init__(
        self,
        architecture: str,
        model: torch.nn.Module,
        classes: tuple[str, ...],
        feature_config: dict,
        encoder: SpikeEncoder | None = None,
        normalization: dict | None = None,
        preprocess_config: dict | None = None,
        metrics: dict | None = None,
    ) -> None:
        if architecture not in {"ann", "snn"}:
            raise ValueError("architecture must be 'ann' or 'snn'")
        self.architecture = architecture
        self.model = model.eval()
        self.classes = tuple(classes)
        self.feature_config = dict(feature_config)
        self.extractor = build_extractor(self.feature_config)
        self.encoder = encoder
        self.normalization = normalization or {}
        self.preprocess_config = PreprocessConfig(**(preprocess_config or {}))
        self.metrics = metrics or {}
        # Fixed-size ANN input width (frames the model was trained on); SNN
        # models are width-agnostic along the frames axis.
        self._expected_frames: int | None = None
        if architecture == "ann":
            cfg = getattr(model, "cfg", None)
            input_dim = getattr(cfg, "input_dim", None)
            if input_dim:
                channels = int(self.feature_config.get("n_mels") or self.feature_config.get("n_mfcc") or 0)
                if channels and input_dim % channels == 0:
                    self._expected_frames = input_dim // channels

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> "Pipeline":
        ckpt = Path(checkpoint_dir)
        manifest_path = ckpt / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json not found in {ckpt}")
        manifest = json.loads(manifest_path.read_text())
        state = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=False)

        arch = manifest["architecture"]
        if arch == "ann":
            model: torch.nn.Module = ANNModel(ANNConfig(**manifest["model_config"]))
        elif arch == "snn":
            model = SNNModel(SNNConfig(**manifest["model_config"]))
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unknown architecture in manifest: {arch}")
        model.load_state_dict(state["model_state"])
        encoder = None
        if manifest.get("encoder_config"):
            encoder = encoder_from_state(state["encoder_state"])
        return cls(
            architecture=arch,
            model=model,
            classes=tuple(manifest["classes"]),
            feature_config=manifest["feature_config"],
            encoder=encoder,
            normalization=manifest.get("normalization"),
            preprocess_config=manifest.get("preprocess_config"),
            metrics=manifest.get("metrics"),
        )

    # ----------------------------------------------------------------- predict
    def predict(self, audio_path: str | Path, validate: bool = True) -> Prediction:
        t0 = time.perf_counter()
        feats = self.extractor.extract_file(audio_path, validate=validate)
        pred = self.predict_array(feats)
        # end-to-end latency includes decoding + preprocessing + features
        pred.latency_ms = (time.perf_counter() - t0) * 1000.0
        return pred

    def predict_proba(self, audio_path: str | Path) -> np.ndarray:
        return self.predict(audio_path).probabilities

    # ------------------------------------------------------------- in-memory
    def predict_signal(self, signal: np.ndarray, sample_rate: int) -> Prediction:
        """Predict from a raw waveform already in memory (streaming windows).

        Applies exactly the same preprocessing/normalisation/encoding chain as
        :meth:`predict`, so streaming and file-level inference stay consistent.
        """
        cfg = self.preprocess_config
        y = np.asarray(signal, dtype=np.float32).reshape(-1)
        if sample_rate != cfg.sample_rate:
            import librosa

            y = librosa.resample(y, orig_sr=sample_rate, target_sr=cfg.sample_rate)
        y = normalize_amplitude(y, cfg)
        target = int(round(cfg.sample_rate * cfg.duration))
        if y.size < target:
            y = np.pad(y, (0, target - y.size))
        y = y[:target]
        return self.predict_array(self.extractor.extract_waveform(y))

    def predict_array(self, feats: np.ndarray) -> Prediction:
        """Predict from a precomputed feature map of shape ``(channels, frames)``."""
        probs, logits, spike_metrics, elapsed = self._infer(feats)
        idx = int(np.argmax(probs))
        return Prediction(
            label=self.classes[idx],
            confidence=float(probs[idx]),
            index=idx,
            logits=logits,
            probabilities=probs,
            latency_ms=elapsed,
            spike_metrics=spike_metrics,
        )

    def _fit_frames(self, feats: np.ndarray) -> np.ndarray:
        """Edge-pad/centre-crop the frame axis to the ANN's trained width.

        Streaming windows and short clips produce fewer (or more) frames than
        the 5 s training input; the dense baseline needs the exact width, so the
        feature map is edge-padded (or cropped) temporally.
        """
        if self._expected_frames is None or feats.shape[-1] == self._expected_frames:
            return feats
        have, want = feats.shape[-1], self._expected_frames
        if have > want:
            start = (have - want) // 2
            return feats[..., start : start + want]
        pad = want - have
        return np.pad(feats, ((0, 0), (0, 0), (0, pad)), mode="edge") if feats.ndim == 3 else np.pad(
            feats, ((0, 0), (0, pad)), mode="edge"
        )

    def _normalise(self, feats: np.ndarray) -> np.ndarray:
        """Apply the training-set z-score normalisation (ANN input only).

        Spike encoders normalise internally using ranges fitted on the training
        features, so their input must stay in the raw feature units.
        """
        if self.architecture != "ann" or not self.normalization:
            return feats
        feats = np.asarray(feats, dtype=np.float32)
        mean = np.asarray(self.normalization["mean"], np.float32)
        std = np.asarray(self.normalization["std"], np.float32)
        if feats.ndim == 3:
            return (feats - mean[None, :, None]) / np.maximum(std[None, :, None], 1e-6)
        return (feats - mean[:, None]) / np.maximum(std[:, None], 1e-6)

    def predict_arrays(self, feats: np.ndarray) -> np.ndarray:
        """Batched prediction from ``(N, channels, frames)``; returns probabilities ``(N, classes)``."""
        feats = self._normalise(np.asarray(feats, dtype=np.float32))
        if self.architecture == "ann":
            feats = self._fit_frames(feats)
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(feats))
            if self.architecture == "ann":
                logits = self.model(x.reshape(x.shape[0], -1))
            else:
                assert self.encoder is not None
                spikes = torch.from_numpy(self.encoder.encode(feats).astype(np.float32))
                outs = [
                    self.model(spikes[i : i + 128]) for i in range(0, spikes.shape[0], 128)
                ]
                logits = torch.cat(outs, dim=0)
        return torch.softmax(logits, dim=1).numpy()

    def _infer(self, feats: np.ndarray):
        t0 = time.perf_counter()
        feats = self._normalise(np.asarray(feats, dtype=np.float32))
        if self.architecture == "ann":
            feats = self._fit_frames(feats)
        spike_metrics: dict[str, float] = {}
        with torch.no_grad():
            if self.architecture == "ann":
                logits = self.model(torch.from_numpy(feats[None].astype(np.float32)))
            else:
                assert self.encoder is not None
                spikes = self.encoder.encode(feats[None])[0]
                spike_metrics = spike_statistics(spikes[None])
                logits = self.model(torch.from_numpy(spikes[None].astype(np.float32)))
        probs = torch.softmax(logits, dim=1)[0].numpy()
        return probs, logits[0].numpy(), spike_metrics, (time.perf_counter() - t0) * 1000.0


def save_checkpoint(
    directory: str | Path,
    architecture: str,
    model: torch.nn.Module,
    classes: tuple[str, ...],
    feature_config: dict,
    encoder: SpikeEncoder | None = None,
    normalization: dict | None = None,
    preprocess_config: dict | None = None,
    metrics: dict | None = None,
    extra: dict | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "encoder_state": encoder.get_state() if encoder is not None else None,
        },
        directory / "model.pt",
    )
    model_cfg = model.cfg.as_dict() if hasattr(model, "cfg") else {}
    manifest = {
        "architecture": architecture,
        "classes": list(classes),
        "feature_config": feature_config,
        "encoder_config": encoder.config() if encoder is not None else None,
        "model_config": model_cfg,
        "normalization": normalization,
        "preprocess_config": preprocess_config,
        "metrics": metrics or {},
        "extra": extra or {},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return directory
