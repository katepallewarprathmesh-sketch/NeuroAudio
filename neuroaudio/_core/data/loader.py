"""Cache-aware feature loading and split loaders.

Feature extraction is expensive relative to model training; features are
computed once per (dataset, config) and cached as a single compressed ``.npz``
keyed by a hash of the feature configuration, so downstream experiments never
recompute them (non-functional requirement: avoid redundant feature extraction).

Normalisation statistics are always derived from the *training* split only
(leakage rule, spec §4.1) and applied unchanged to validation/test.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .dataset import ESC50, Sample, Split

__all__ = ["FeatureSet", "load_features", "save_features", "normalise_from_train"]


@dataclass
class FeatureSet:
    """Features for a fixed sample list, with class bookkeeping."""

    clip_ids: list[str]
    targets: np.ndarray  # (N,) int64
    features: np.ndarray  # (N, ...) float32; layout depends on the extractor
    classes: tuple[str, ...]
    layout: str  # "2d" for flat vectors, "tsc" for (channels, frames)

    def __len__(self) -> int:
        return len(self.clip_ids)

    def subset(self, indices: np.ndarray | Sequence[int]) -> "FeatureSet":
        idx = np.asarray(indices)
        return FeatureSet(
            clip_ids=[self.clip_ids[i] for i in idx],
            targets=self.targets[idx],
            features=self.features[idx],
            classes=self.classes,
            layout=self.layout,
        )


def _extraction_config(config: dict) -> dict:
    """Keep only the keys :class:`FeatureConfig` understands."""
    import dataclasses

    from ..audio.features import FeatureConfig

    allowed = {f.name for f in dataclasses.fields(FeatureConfig)}
    return {k: v for k, v in dict(config).items() if k in allowed}


def _config_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def load_features(
    dataset: ESC50,
    samples: Sequence[Sample],
    extractor_config: dict,
    cache_dir: str | Path,
) -> FeatureSet:
    """Return cached features for ``samples``, computing them on first use."""
    from ..audio.features import build_extractor

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # The fingerprint may carry front-end keys (e.g. ``transform``) that are not
    # feature-extraction parameters: hash the full payload, but only pass known
    # extraction fields to the extractor.
    cfg_hash = _config_hash(extractor_config)
    extractor_config = _extraction_config(extractor_config)
    path = cache_dir / f"features_{cfg_hash}.npz"

    ids_needed = [s.clip_id for s in samples]
    if path.exists():
        fs = _read_cache(path, dataset.classes)
        if fs is not None and fs.clip_ids == ids_needed:
            return fs

    extractor = build_extractor(extractor_config)
    feats = []
    for i, s in enumerate(samples):
        feats.append(extractor.extract_file(s.path, validate=True))
        if (i + 1) % 250 == 0 or i + 1 == len(samples):
            print(f"  extracting features: {i + 1}/{len(samples)}", flush=True)
    arr = np.stack(feats, axis=0).astype(np.float32)
    fs = FeatureSet(
        clip_ids=ids_needed,
        targets=np.array([s.target for s in samples], dtype=np.int64),
        features=arr,
        classes=dataset.classes,
        layout=extractor.layout,
    )
    save_features(fs, path, extractor_config)
    return fs


def save_features(fs: FeatureSet, path: str | Path, extractor_config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        clip_ids=np.array(fs.clip_ids),
        targets=fs.targets,
        features=fs.features,
        layout=fs.layout,
        extractor_config=np.array(json.dumps(extractor_config, sort_keys=True)),
    )


def _read_cache(path: Path, classes: tuple[str, ...]) -> FeatureSet | None:
    try:
        data = np.load(path, allow_pickle=False)
        return FeatureSet(
            clip_ids=[str(x) for x in data["clip_ids"]],
            targets=data["targets"],
            features=data["features"],
            classes=classes,
            layout=str(data["layout"]),
        )
    except Exception:  # noqa: BLE001 - corrupt cache is recomputed
        return None


def normalise_from_train(
    train: np.ndarray, others: Sequence[np.ndarray]
) -> tuple[list[np.ndarray], dict]:
    """Per-feature z-score statistics fitted on the training array only.

    For ``(N, C, T)`` time-series features the statistics are computed per
    channel ``(C,)``. Returns normalised arrays and the stats for checkpointing.
    """
    axis = tuple(range(train.ndim - 2)) if train.ndim == 3 else (0,)
    if train.ndim == 3:  # (N, C, T): reduce over N and T -> per channel
        mean = train.mean(axis=(0, 2), keepdims=False)
        std = train.std(axis=(0, 2), keepdims=False)
        shape = (1, -1, 1)
    else:
        mean = train.mean(axis=0)
        std = train.std(axis=0)
        shape = (1, -1)
    std = np.where(std < 1e-6, 1.0, std)
    stats = {"mean": np.asarray(mean, np.float32), "std": np.asarray(std, np.float32)}

    def _norm(x: np.ndarray) -> np.ndarray:
        return ((x - stats["mean"].reshape(shape)) / stats["std"].reshape(shape)).astype(
            np.float32
        )

    return [_norm(a) for a in (train, *others)], {
        "mean": stats["mean"].tolist(),
        "std": stats["std"].tolist(),
    }


def split_features(
    dataset: ESC50, split: Split, extractor_config: dict, cache_dir: str | Path
) -> tuple[FeatureSet, FeatureSet, FeatureSet]:
    """Feature sets for (train, val, test), reusing one cache file per config."""
    parts = []
    for name, samples in (("train", split.train), ("val", split.val), ("test", split.test)):
        if not samples:
            parts.append(
                FeatureSet([], np.zeros(0, np.int64), np.zeros((0,), np.float32),
                           dataset.classes, "2d")
            )
            continue
        parts.append(load_features(dataset, samples, extractor_config, cache_dir))
    return tuple(parts)  # type: ignore[return-value]
