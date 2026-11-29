"""Public API for the NeuroAudio pipeline (spec §6).

Application-level entry point. Internal modules live under ``neuroaudio._core``
and are not part of the stable interface.

    import neuroaudio.api as na

    model = na.AudioClassifier(architecture="snn", encoder="latency")
    model.train(dataset="esc50", data_root="data/esc50", epochs=50)
    result = model.evaluate(split="test")
    print(result.accuracy)

    prediction = model.predict("sample.wav")
    print(prediction.label, prediction.confidence)

    ann = na.AudioClassifier(architecture="ann")      # matched baseline
    ann.train(dataset="esc50", data_root="data/esc50", epochs=50)

Everything is seeded and checkpointed under ``run_dir`` so experiments can be
reproduced from the saved manifest alone (``AudioClassifier.load(run_dir)``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ._core.audio.preprocessing import PreprocessConfig
from ._core.data.dataset import ESC50, Split
from ._core.data.loader import FeatureSet, normalise_from_train, split_features
from ._core.encoding.encoders import SpikeEncoder, build_encoder, list_encoders, spike_statistics
from ._core.encoding.transforms import TRANSFORMS, apply_transform, list_transforms
from ._core.deploy import (
    DeployedPipeline,
    export_snn_deployment,
    list_devices,
    register_device,
)
from ._core.evaluation.metrics import ClassificationMetrics, classification_metrics
from ._core.evaluation.profiling import measure_latency, measure_model, peak_rss_mb, snn_activity
from ._core.evaluation.report import compare_markdown, plot_confusion, plot_training, save_report
from ._core.export.neurobench import export_results
from ._core.inference import streaming as _streaming
from ._core.inference.classifier import Pipeline, Prediction, save_checkpoint
from ._core.models.ann import ANNConfig, ANNModel, count_parameters
from ._core.models.snn import SNNConfig, SNNModel
from ._core.models.sparsity import SparsityConfig
from ._core.models.training import TrainConfig, fit_ann, fit_snn

__all__ = [
    "AudioClassifier",
    "EvalResult",
    "Prediction",
    "Dataset",
    "DatasetRegistry",
    "PreprocessConfig",
    "TrainConfig",
    "ANNConfig",
    "SNNConfig",
    "build_encoder",
    "list_encoders",
    "list_transforms",
    "DeployedPipeline",
    "export_snn_deployment",
    "list_devices",
    "register_device",
    "stream_file",
    "export_results",
    "compare_markdown",
    "ESC50",
]

_DEFAULT_ANCHOR = {"n_mels": 64, "steps": 100, "time_slices": 4, "width": 256}


class DatasetRegistry:
    """Adapter registry; additional datasets register a loader returning an ESC50-like object."""

    _registry: dict[str, Any] = {}

    @classmethod
    def register(cls, name: str, loader) -> None:
        cls._registry[name] = loader

    @classmethod
    def get(cls, name: str):
        if name not in cls._registry:
            raise KeyError(
                f"Unknown dataset {name!r}. Registered: {sorted(cls._registry)}"
            )
        return cls._registry[name]

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry)


class Dataset:
    """Convenience loader for supported datasets."""

    @staticmethod
    def load(name: str = "esc50", root: str | Path | None = None, validate: bool = True):
        if name != "esc50":
            raise ValueError(
                f"Dataset {name!r} is not supported yet; add it with "
                "DatasetRegistry.register(name, loader) and a DatasetAdapter."
            )
        if root is None:
            raise ValueError("root is required for esc50 (checkout of the ESC-50 repository)")
        return ESC50(root=root, validate=validate)


def _resolve_dataset(dataset: str | ESC50, data_root: str | Path | None) -> ESC50:
    if isinstance(dataset, ESC50):
        return dataset
    return Dataset.load(dataset, root=data_root)


@dataclass
class EvalResult:
    """Classification metrics plus measured/derived compute metrics for one split."""

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    per_class: dict[str, dict[str, float]]
    confusion: np.ndarray
    n_samples: int
    split: str
    compute: dict[str, Any] = field(default_factory=dict)
    neuromorphic: dict[str, Any] = field(default_factory=dict)
    predictions: np.ndarray | None = None
    targets: np.ndarray | None = None
    report: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_metrics(cls, m: ClassificationMetrics, split: str, **kwargs) -> "EvalResult":
        return cls(
            accuracy=m.accuracy,
            precision_macro=m.precision_macro,
            recall_macro=m.recall_macro,
            f1_macro=m.f1_macro,
            precision_weighted=m.precision_weighted,
            recall_weighted=m.recall_weighted,
            f1_weighted=m.f1_weighted,
            per_class=m.per_class,
            confusion=m.confusion,
            n_samples=m.n_samples,
            split=split,
            **kwargs,
        )

    def summary(self) -> dict:
        out = {
            "split": self.split,
            "accuracy": round(self.accuracy, 6),
            "precision_macro": round(self.precision_macro, 6),
            "recall_macro": round(self.recall_macro, 6),
            "f1_macro": round(self.f1_macro, 6),
            "n_samples": self.n_samples,
        }
        out.update(self.compute)
        if self.neuromorphic:
            out["neuromorphic"] = self.neuromorphic
        return out

    def __str__(self) -> str:
        return (
            f"EvalResult(split={self.split!r}, accuracy={self.accuracy:.4f}, "
            f"f1_macro={self.f1_macro:.4f}, n={self.n_samples})"
        )

    def save(self, path: str | Path) -> Path:
        return save_report(self.report, path)


class AudioClassifier:
    """Train, evaluate and run one audio classifier (ANN or SNN).

    Parameters
    ----------
    architecture:
        ``"ann"`` (dense baseline / optional CNN) or ``"snn"`` (LIF network on
        encoded spikes).
    encoder:
        Spike encoder name for SNN runs: ``"rate"``, ``"latency"``,
        ``"population"``, ``"delta"``, ``"threshold"``, or ``"sensor2spike"``
        (the Sensor2Spike package adapter). Ignored for ANN runs.
    feature:
        ``"logmel"`` (default) or ``"mfcc"``.
    n_mels / n_mfcc / n_fft / hop_length:
        Feature-extraction settings (see ``_core/audio/features``).
    steps:
        Number of simulation time bins produced by the encoder.
    neurons_per_channel:
        Population size for the ``latency`` / ``population`` encoders (default 8,
        giving 512 encoder neurons for a 64-band log-Mel input).
    hidden:
        Hidden-layer widths for both architectures (same widths by default, so
        the parameter counts differ only by the spiking layers' recurrent state).
    run_dir:
        Where checkpoints, reports and plots are written. Defaults to
        ``runs/<architecture>_<encoder>_<timestamp>``.
    seed:
        Master seed for splitting, initialisation, batching and encoders.
    """

    def __init__(
        self,
        architecture: str = "snn",
        encoder: str | Mapping[str, Any] = "latency",
        *,
        feature: str = "logmel",
        transform: str = "none",
        n_mels: int = 64,
        n_mfcc: int = 40,
        n_fft: int = 512,
        hop_length: int = 512,
        sample_rate: int = 22050,
        duration: float = 5.0,
        steps: int = 100,
        neurons_per_channel: int = 8,
        hidden: Sequence[int] = (256, 128),
        dropout: float | None = None,
        beta: float = 0.9,
        threshold: float = 1.0,
        time_slices: int = 4,
        snn_backend: str = "snntorch",
        neuron: str = "lif",
        qat_epochs: int = 0,
        qat_bits: int = 8,
        recurrent: float = 0.0,
        synapse_sparsity: float = 0.0,
        temporal_pooling: str = "mean",
        device: str = "cpu",
        seed: int = 0,
        run_dir: str | Path | None = None,
        cache_dir: str | Path = "cache",
    ) -> None:
        if architecture not in {"ann", "snn"}:
            raise ValueError("architecture must be 'ann' or 'snn'")
        if feature not in {"logmel", "mfcc"}:
            raise ValueError("feature must be 'logmel' or 'mfcc'")
        if transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {', '.join(TRANSFORMS)}")
        self.architecture = architecture
        self.seed = seed
        self.device = device
        if isinstance(encoder, Mapping):
            encoder_cfg: dict = {"steps": steps, **dict(encoder)}
        else:
            encoder_cfg = {"encoder": encoder, "steps": steps}
        if encoder_cfg.get("encoder") in {"latency", "population"}:
            encoder_cfg.setdefault("neurons_per_channel", neurons_per_channel)
        self.encoder_config = encoder_cfg if architecture == "snn" else None

        self.feature_config = {
            "kind": feature,
            "n_mels": n_mels,
            "n_mfcc": n_mfcc,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": n_fft,
            "sample_rate": sample_rate,
            "duration": duration,
        }
        self.preprocess_config = {
            "sample_rate": sample_rate,
            "duration": duration,
            "mono": True,
            "normalize": "peak",
            "target_peak": 0.95,
        }
        self.transform = transform
        self.hidden = tuple(int(h) for h in hidden)
        self.dropout = dropout if dropout is not None else (0.3 if architecture == "ann" else 0.1)
        self.beta, self.threshold = beta, threshold
        self.time_slices = int(time_slices)
        self.snn_backend = snn_backend
        self.neuron = neuron
        self.qat_epochs = int(qat_epochs)
        self.qat_bits = int(qat_bits)
        self.recurrent = float(recurrent)
        self.synapse_sparsity = float(synapse_sparsity)
        self.temporal_pooling = temporal_pooling
        self.cache_dir = Path(cache_dir)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        default_name = f"{architecture}_{encoder_cfg.get('encoder', 'none')}_{stamp}"
        self.run_dir = Path(run_dir) if run_dir is not None else Path("runs") / default_name

        self.encoder: SpikeEncoder | None = None
        self.model: torch.nn.Module | None = None
        self.classes: tuple[str, ...] | None = None
        self.normalization: dict | None = None
        self.train_info: dict | None = None
        self.calibration: dict | None = None
        self.history: dict | None = None
        self.dataset_info: dict | None = None
        self._features: dict[str, FeatureSet] = {}
        self._spikes: dict[str, torch.Tensor] = {}
        self._ann_inputs: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def name(self) -> str:
        return f"{self.architecture}" + (
            f" + {self.encoder_config['encoder']}" if self.encoder_config else ""
        )

    def _require_trained(self) -> Pipeline:
        if self.model is None or self.classes is None:
            raise RuntimeError("Call train() (or load()) before inference/evaluation.")
        return Pipeline(
            architecture=self.architecture,
            model=self.model,
            classes=self.classes,
            feature_config=self.feature_config,
            transform=self.transform,
            encoder=self.encoder,
            normalization=self.normalization,
            preprocess_config=self.preprocess_config,
            metrics=(self.train_info or {}).get("metrics", {}),
        )

    def _prepare_inputs(
        self, split: Split, dataset: ESC50, fit: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        train_fs, val_fs, test_fs = split_features(
            dataset, split, self._cache_key(), self.cache_dir
        )
        self._features = {"train": train_fs, "val": val_fs, "test": test_fs}
        arrs, stats = normalise_from_train(
            train_fs.features, [val_fs.features, test_fs.features]
        )
        if fit:
            self.normalization = stats
        elif self.normalization is not None:  # reuse the checkpoint's statistics
            arrs = _normalise_with(self.normalization, [train_fs.features, val_fs.features, test_fs.features])

        out: dict[str, torch.Tensor] = {}
        if self.architecture == "ann":
            # The MLP baseline consumes flat feature vectors (N, C*T).
            for k, a in zip(("train", "val", "test"), arrs):
                out[k] = torch.from_numpy(np.ascontiguousarray(
                    a.reshape(a.shape[0], -1))).float()
            self._ann_inputs = out
            return out["train"], out
        # SNN: fit the encoder on TRAIN features only (no leakage), then encode.
        # Spikes are kept as uint8 tensors, the model casts to float inside its
        # forward pass, so we never materialise a (N, steps, neurons) float32
        # copy (~4x the memory). The test split is encoded on demand during
        # evaluation, one chunk at a time.
        # NOTE: encoders normalise internally (min-max ranges fitted on the
        # training features), so they consume the raw feature arrays, applying
        # the z-score normalisation first would double-normalise and pin most
        # values to a single extreme (all-ones spike trains).
        raw = {
            "train": apply_transform(train_fs.features, self.transform),
            "val": apply_transform(val_fs.features, self.transform),
            "test": apply_transform(test_fs.features, self.transform),
        }
        if self.encoder is None or fit:
            self.encoder = build_encoder(self.encoder_config)  # type: ignore[arg-type]
            # Fit on the transformed representation the encoder will actually
            # consume (band count changes with onset_contrast).
            self.encoder.fit(raw["train"])
        for k, a in (("train", raw["train"]), ("val", raw["val"])):
            spikes = self.encoder.encode(a)  # (N, steps, neurons) uint8
            out[k] = torch.from_numpy(np.ascontiguousarray(spikes))
        self._spikes = dict(out)
        return out["train"], out

    def _cache_key(self) -> dict:
        """Feature-cache identity: extraction config + front-end transform.

        The transform changes the band count and the stored statistics, so it
        must be part of the cache fingerprint or a run could silently reuse
        frames produced by a different configuration.
        """
        return {**self.feature_config, "transform": self.transform}

    def _build_model(self, input_width: int, num_classes: int) -> torch.nn.Module:
        if self.architecture == "ann":
            cfg = ANNConfig(
                kind="mlp",
                input_dim=input_width,
                num_classes=num_classes,
                hidden=self.hidden,
                dropout=float(self.dropout),
            )
            return ANNModel(cfg)
        cfg = SNNConfig(
            input_dim=input_width // self.time_slices,
            num_classes=num_classes,
            hidden=self.hidden,
            beta=self.beta,
            threshold=self.threshold,
            dropout=float(self.dropout),
            backend=self.snn_backend,
            time_slices=self.time_slices,
            neuron=self.neuron,
            recurrent=self.recurrent,
            synapse_sparsity=self.synapse_sparsity,
            temporal_pooling=self.temporal_pooling,
        )
        return SNNModel(cfg)

    # -------------------------------------------------------------------- train
    def train(
        self,
        dataset: str | ESC50 = "esc50",
        data_root: str | Path | None = None,
        *,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        test_fold: int = 5,
        val_fold: int = 4,
        val_fraction_within_train: float | None = None,
        patience: int = 8,
        label_smoothing: float = 0.0,
        calibrate_activity: bool = True,
        sparsity_penalty: float = 0.0,
        sparsity_target_rate: float = 0.05,
        checkpoint: bool = True,
        verbose: bool = True,
        **train_kwargs: Any,
    ) -> "AudioClassifier":
        """Train on ESC-50 with the documented split protocol and checkpoint."""
        ds = _resolve_dataset(dataset, data_root)
        split = ds.split(
            test_fold=test_fold, val_fold=val_fold,
            val_fraction_within_train=val_fraction_within_train, seed=self.seed,
        )
        self.classes = ds.classes
        self.dataset_info = {
            "name": "esc50",
            "version": ds.version,
            "root": str(ds.root),
            "splits": split.summary(),
            "protocol": {
                "test_fold": test_fold,
                "val_fold": val_fold,
                "val_fraction_within_train": val_fraction_within_train,
            },
            "num_classes": ds.num_classes,
        }
        if verbose:
            print(f"[{self.name}] split: {json.dumps(split.summary())}")

        train_t, splits_t = self._prepare_inputs(split, ds, fit=True)
        val_t = splits_t["val"]
        input_width = int(train_t.shape[-1])
        self.model = self._build_model(input_width, ds.num_classes)
        if self.architecture == "snn" and calibrate_activity:
            # Data-dependent initialisation (training data only): scales each
            # layer so the LIF stack starts in a responsive firing regime
            # instead of silent/saturated. Frozen into the weights afterwards.
            self.calibration = self.model.calibrate_activity(train_t)  # type: ignore[attr-defined]
            if verbose:
                print(f"[{self.name}] activity calibration: "
                      + ", ".join(f"{k}={v:.3f}" for k, v in self.calibration.items()), flush=True)
        else:
            self.calibration = None

        cfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            seed=self.seed,
            device=self.device,
            label_smoothing=label_smoothing,
            sparsity=SparsityConfig(penalty=sparsity_penalty,
                                    target_rate=sparsity_target_rate),
            **train_kwargs,
        )
        qat_info = None
        qat_config = None
        if self.architecture == "snn" and int(self.qat_epochs) > 0:
            from ._core.deploy.qat import QATConfig

            qat_config = QATConfig(epochs=self.qat_epochs, bits=self.qat_bits, seed=self.seed)
        on_epoch = None
        if verbose:
            def on_epoch(epoch, history):  # noqa: ANN001
                va = history["val_acc"][-1]
                va_s = f"{va:.4f}" if va == va else "n/a"
                print(
                    f"[{self.name}] epoch {epoch:3d} | train loss "
                    f"{history['train_loss'][-1]:.4f} acc {history['train_acc'][-1]:.4f} | "
                    f"val loss {history['val_loss'][-1]:.4f} acc {va_s}",
                    flush=True,
                )

        train_y = torch.from_numpy(np.asarray(self._features["train"].targets, np.int64))
        val_y = torch.from_numpy(np.asarray(self._features["val"].targets, np.int64))
        if self.architecture == "ann":
            self.history, self.train_info = fit_ann(
                self.model, train_t, train_y, val_t, val_y, cfg, on_epoch=on_epoch,
            )
        else:
            self.history, self.train_info = fit_snn(
                self.model, train_t, train_y, val_t, val_y, cfg, on_epoch=on_epoch,
            )
            if qat_config is not None:
                # quantisation-aware fine-tune against the integer weight grid,
                # on training data only, before the checkpoint is written
                from ._core.deploy.qat import qat_finetune

                qat_info = qat_finetune(self.model, train_t, train_y, val_t, val_y, qat_config)
                self.train_info["qat"] = {
                    k: qat_info[k] for k in ("train_acc_before", "train_acc_after",
                                             "val_acc_before", "val_acc_after", "best_epoch")
                }

        if checkpoint:
            self._save()
        if verbose:
            print(
                f"[{self.name}] best epoch {self.train_info['best_epoch']} | "
                f"val acc {self.train_info['best_val_acc']:.4f} | "
                f"checkpoint: {self.run_dir}"
            )
        return self

    # ----------------------------------------------------------------- evaluate
    def evaluate(
        self,
        split: str = "test",
        dataset: str | ESC50 | None = None,
        data_root: str | Path | None = None,
        *,
        save: bool = True,
        plots: bool = True,
        verbose: bool = False,
    ) -> EvalResult:
        """Evaluate on ``"train"``, ``"val"`` or ``"test"``; returns an :class:`EvalResult`."""
        if self.model is None:
            raise RuntimeError("train() or load() first")
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        ds = _resolve_dataset(dataset, data_root) if dataset is not None else None
        prepared = bool(self._spikes) if self.architecture == "snn" else bool(self._ann_inputs)
        if ds is not None and not prepared:
            proto = (self.dataset_info or {}).get("protocol", {}) if self.dataset_info else {}
            s = ds.split(
                test_fold=proto.get("test_fold", 5),
                val_fold=proto.get("val_fold", 4),
                val_fraction_within_train=proto.get("val_fraction_within_train"),
                seed=self.seed,
            )
            self._prepare_inputs(s, ds, fit=False)
        if not (self._spikes if self.architecture == "snn" else self._ann_inputs):
            raise RuntimeError("No data prepared; pass dataset= to evaluate() or call train().")
        targets = np.asarray(self._features[split].targets)

        pipe = self._require_trained()
        self.model.eval()
        feats_all = self._features[split].features
        # Batched, chunked inference keeps peak memory bounded by the chunk size
        # instead of the encoded test set (100 x 400 x 1024 spikes ~ 40 MB alone).
        chunk = 64
        preds_parts, prob_parts = [], []
        spike_totals = {"total_spikes": 0, "neurons": 0, "samples": 0, "steps": 0}
        act: dict | None = None
        t0 = time.perf_counter()
        for start in range(0, feats_all.shape[0], chunk):
            batch = feats_all[start : start + chunk]
            probs = pipe.predict_arrays(batch)
            prob_parts.append(probs)
            preds_parts.append(probs.argmax(1))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds = np.concatenate(preds_parts)
        probs_all = np.concatenate(prob_parts)
        if self.architecture == "snn":
            # Spike accounting + SynOps on one representative chunk (exact per-sample
            # values scale linearly, so the chunk is a valid mean estimate).
            sample = feats_all[:chunk]
            assert self.encoder is not None
            spikes = self.encoder.encode(apply_transform(sample, self.transform))
            spike_totals["total_spikes"] = int(spikes.sum())
            spike_totals["samples"] = int(spikes.shape[0])
            spike_totals["steps"] = int(spikes.shape[1])
            spike_totals["neurons"] = int(spikes.shape[2])
            act = snn_activity(self.model, torch.from_numpy(spikes.astype(np.float32)))
        metrics = classification_metrics(targets, preds, classes=self.classes)
        if verbose:
            print(f"[{self.name}] {split}: acc {metrics.accuracy:.4f} f1 {metrics.f1_macro:.4f}")

        per_sample_ms = elapsed_ms / max(len(targets), 1)
        compute = {
            "input": f"{len(targets)} samples",
            "inference_latency": {
                "mean_ms": round(per_sample_ms, 4),
                "batch_total_ms": round(elapsed_ms, 2),
                "throughput_samples_per_s": round(1000.0 * len(targets) / max(elapsed_ms, 1e-9), 2),
                "note": "feature extraction and spike encoding excluded (measured separately)",
            },
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }
        neuromorphic: dict = {}
        if self.architecture == "snn" and act is not None:
            neuromorphic.update(
                {
                    "encoder_spike_total": spike_totals["total_spikes"],
                    "encoder_neurons_per_sample": spike_totals["neurons"],
                    "encoder_steps": spike_totals["steps"],
                    "encoder_spike_density": spike_totals["total_spikes"]
                    / max(spike_totals["neurons"] * spike_totals["steps"] * spike_totals["samples"], 1),
                    "encoder_mean_spikes_per_sample": spike_totals["total_spikes"]
                    / max(spike_totals["samples"], 1),
                    "total_spikes": act["total_spikes"],
                    "mean_firing_rate": act["mean_firing_rate"],
                    "neuron_updates": act["neuron_updates"],
                    "synops": act["synops"],
                    "ann_equivalent_macs": act["ann_equivalent_macs"],
                    "synops_over_macs": act["synops_over_macs"],
                    "measured_on_samples": int(min(chunk, len(targets))),
                    "note": "spike counts and SynOps are activity counters, NOT energy measurements",
                }
            )

        model_metrics = {} if self.model is None else measure_model(self.model)
        report = {
            "architecture": self.architecture,
            "encoder": self.encoder_config["encoder"] if self.encoder_config else None,
            "run_dir": str(self.run_dir),
            "seed": self.seed,
            "dataset": self.dataset_info or {"name": "esc50", "split": split},
            "feature_config": self.feature_config,
            "encoder_config": self.encoder_config,
            "transform": self.transform,
            "normalization": self.normalization,
            "model_config": self.model.cfg.as_dict() if hasattr(self.model, "cfg") else {},
            "training": {k: v for k, v in (self.train_info or {}).items() if k != "config"},
            "training_config": (self.train_info or {}).get("config"),
            "split": split,
            "classification": metrics.summary(),
            "footprint": model_metrics,
            "compute": compute,
            "probabilities_summary": {
                "mean_confidence": round(float(probs_all.max(axis=1).mean()), 4),
            },
            "neuromorphic": neuromorphic,
            "per_class": metrics.per_class,
            "confusion": metrics.confusion.tolist(),
        }
        if save:
            out = self.run_dir / "results"
            tag = f"{self.architecture}_{split}"
            save_report(report, out / f"{tag}.json")
            if plots:
                try:
                    plot_confusion(metrics.confusion, list(self.classes or []), out / f"{tag}_confusion.png")
                    # the training curve is one curve per run: writing it once for
                    # every split tripled the artefact size for no extra information
                    if self.history:
                        curve = out / f"{self.architecture}_train_training.png"
                        if not curve.exists():
                            plot_training(self.history, f"{self.name} (train)", curve)
                except Exception:  # noqa: BLE001 - plots are best-effort
                    pass
        return EvalResult.from_metrics(
            metrics,
            split=split,
            compute={"latency": compute["inference_latency"], "peak_rss_mb": compute["peak_rss_mb"],
                     "footprint": model_metrics},
            neuromorphic=neuromorphic,
            predictions=preds,
            targets=targets,
            report=report,
        )

    def evaluate_all(self, dataset: str | ESC50 | None = None, data_root=None, **kw) -> dict[str, EvalResult]:
        return {
            s: self.evaluate(s, dataset=dataset, data_root=data_root, **kw)
            for s in ("train", "val", "test")
        }

    # ---------------------------------------------------------------- inference
    def deploy(self, device: str = "host") -> DeployedPipeline:
        """Run the spiking stage on a device (``host`` by default) with parity checks."""
        return DeployedPipeline(self._require_trained(), device=device)

    def export_deployment(
        self,
        out_dir: str | Path,
        *,
        bits: int = 8,
        device: str = "host",
    ) -> dict:
        """Write device-ready artefacts (topology, weight scales, encoder state)."""
        return export_snn_deployment(
            self._require_trained(), out_dir, bits=bits, device=device, classes=self.classes
        )

    def predict(self, audio_path: str | Path, validate: bool = True) -> Prediction:
        """Classify one audio file; returns :class:`Prediction`."""
        return self._require_trained().predict(audio_path, validate=validate)

    def predict_batch(self, audio_paths: Sequence[str | Path]) -> list[Prediction]:
        pipe = self._require_trained()
        return [pipe.predict(p) for p in audio_paths]

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        """Class probabilities for precomputed features ``(N, channels, frames)``."""
        return self._require_trained().predict_arrays(features)

    def stream(self, audio_path: str | Path, window_s: float | None = None, overlap: float = 0.5):
        """Streaming simulation over a prerecorded file (spec §4.8)."""
        return _streaming.stream_file(self._require_trained(), audio_path, window_s, overlap)

    def _run_model(self, x: torch.Tensor) -> torch.Tensor:
        """Run the SNN in chunks (bounded memory for long spike sequences)."""
        assert self.model is not None
        chunk = 256
        outs = []
        with torch.no_grad():
            for start in range(0, x.shape[0], chunk):
                outs.append(self.model(x[start : start + chunk].to(self.device)))
        return torch.cat(outs, dim=0)

    # ------------------------------------------------------------ persistence
    def _save(self) -> None:
        assert self.model is not None and self.classes is not None
        metrics = {}
        if self.history:
            metrics = {
                "best_val_acc": (self.train_info or {}).get("best_val_acc"),
                "best_epoch": (self.train_info or {}).get("best_epoch"),
            }
        save_checkpoint(
            self.run_dir,
            self.architecture,
            self.model,
            self.classes,
            self.feature_config,
            transform=self.transform,
            encoder=self.encoder,
            normalization=self.normalization,
            preprocess_config=self.preprocess_config,
            metrics=metrics,
            extra={
                "dataset": self.dataset_info,
                "train_info": {k: v for k, v in (self.train_info or {}).items() if k != "config"},
                "train_config": (self.train_info or {}).get("config"),
                "encoder_config": self.encoder_config,
                "transform": self.transform,
                "seed": self.seed,
                "calibration": self.calibration,
            },
        )
        if self.history:
            (Path(self.run_dir) / "history.json").write_text(json.dumps(self.history, indent=2))
        sd = Path(self.run_dir) / "dataset.json"
        if self.dataset_info:
            sd.write_text(json.dumps(self.dataset_info, indent=2))

    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> "AudioClassifier":
        """Restore a checkpointed model, including its fitted encoder."""
        pipe = Pipeline.load(checkpoint_dir)
        manifest = json.loads((Path(checkpoint_dir) / "manifest.json").read_text())
        obj = cls.__new__(cls)
        obj.architecture = pipe.architecture
        obj.seed = manifest.get("extra", {}).get("seed", 0)
        obj.device = "cpu"
        obj.encoder_config = manifest.get("encoder_config")
        obj.transform = manifest.get("transform") or manifest.get("feature_transform") or "none"
        obj.feature_config = manifest["feature_config"]
        obj.preprocess_config = manifest.get("preprocess_config") or {}
        model_cfg = manifest.get("model_config") or {}
        obj.hidden = tuple(model_cfg.get("hidden", (256, 128)))
        obj.dropout = model_cfg.get("dropout", 0.1)
        obj.beta = model_cfg.get("beta", 0.9)
        obj.threshold = model_cfg.get("threshold", 1.0)
        obj.time_slices = model_cfg.get("time_slices", 4)
        obj.snn_backend = model_cfg.get("backend", "snntorch")
        obj.cache_dir = Path("cache")
        obj.run_dir = Path(checkpoint_dir)
        obj.encoder = pipe.encoder
        obj.model = pipe.model
        obj.classes = pipe.classes
        obj.normalization = pipe.normalization
        obj.train_info = {"metrics": pipe.metrics}
        obj.calibration = manifest.get("extra", {}).get("calibration")
        obj.history = None
        obj.dataset_info = manifest.get("extra", {}).get("dataset")
        obj._features = {}
        obj._spikes = {}
        obj._ann_inputs = {}
        return obj

    # -------------------------------------------------------------------- misc
    def info(self) -> dict:
        return {
            "architecture": self.architecture,
            "encoder": self.encoder_config,
            "feature": self.feature_config,
            "transform": self.transform,
            "hidden": list(self.hidden),
            "run_dir": str(self.run_dir),
            "trained": self.model is not None,
            "parameters": count_parameters(self.model) if self.model is not None else None,
            "train_info": self.train_info,
        }


def _normalise_with(stats: dict, arrays):
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    out = []
    for a in arrays:
        if a.ndim == 3:
            out.append(((a - mean[None, :, None]) / np.maximum(std[None, :, None], 1e-6)).astype(np.float32))
        else:
            out.append(((a - mean[None]) / np.maximum(std[None], 1e-6)).astype(np.float32))
    return out


def stream_file(classifier: AudioClassifier, audio_path: str | Path, window_s: float | None = None,
                overlap: float = 0.5):
    """Module-level streaming helper mirroring ``AudioClassifier.stream``."""
    return classifier.stream(audio_path, window_s=window_s, overlap=overlap)


def _chunked_ann(model, x: torch.Tensor, chunk: int = 512, device: str = "cpu") -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for start in range(0, x.shape[0], chunk):
            outs.append(model(x[start : start + chunk].to(device)))
    return torch.cat(outs, dim=0)
