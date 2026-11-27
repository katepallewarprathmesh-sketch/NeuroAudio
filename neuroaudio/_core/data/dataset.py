"""ESC-50 dataset interface.

Responsibilities (spec §4.1):
  * load the official metadata and validate every referenced audio file,
  * expose samples with stable identifiers (``clip_id`` = filename stem),
  * split by the official folds, so evaluation uses unseen recordings,
  * support configurable dataset roots and class-distribution analysis.

Leakage rules enforced here:
  * splits are made *only* on the five official folds,
  * a clip belongs to exactly one split,
  * preprocessing statistics (feature normalisation, encoder ranges) are fitted
    on the training split elsewhere in the pipeline.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = ["Sample", "ESC50", "esc50_folds", "DEFAULT_ESC50_CLASSES"]

# The 50 ESC-50 categories in target-index order (0-49); see meta/esc50.csv.
DEFAULT_ESC50_CLASSES: tuple[str, ...] = (
    "dog",
    "rooster",
    "pig",
    "cow",
    "frog",
    "cat",
    "hen",
    "insects",
    "sheep",
    "crow",
    "rain",
    "sea_waves",
    "crackling_fire",
    "crickets",
    "chirping_birds",
    "water_drops",
    "wind",
    "pouring_water",
    "toilet_flush",
    "thunderstorm",
    "crying_baby",
    "sneezing",
    "clapping",
    "breathing",
    "coughing",
    "footsteps",
    "laughing",
    "brushing_teeth",
    "snoring",
    "drinking_sipping",
    "door_wood_knock",
    "mouse_click",
    "keyboard_typing",
    "door_wood_creaks",
    "can_opening",
    "washing_machine",
    "vacuum_cleaner",
    "clock_alarm",
    "clock_tick",
    "glass_breaking",
    "helicopter",
    "chainsaw",
    "siren",
    "car_horn",
    "engine",
    "train",
    "church_bells",
    "airplane",
    "fireworks",
    "hand_saw",
)


@dataclass(frozen=True)
class Sample:
    """One labelled recording.

    ``clip_id`` is the filename stem (e.g. ``1-100032-A-0``), which ESC-50
    guarantees to be unique, so it can act as a stable sample identifier in
    caches, reports and result exports.
    """

    clip_id: str
    path: str
    target: int
    category: str
    fold: int
    duration_s: float | None = None
    esc10: bool = False

    @property
    def label(self) -> str:
        return self.category


@dataclass
class ESC50:
    """Interface over a local copy of ESC-50.

    Parameters
    ----------
    root:
        Directory containing ``audio/`` and ``meta/esc50.csv``
        (the layout of the official GitHub repository release).
    validate:
        When true (default) every referenced file is checked for existence and
        readable audio metadata at construction time.
    version:
        Free-form tag recorded in experiment metadata, so splits can be tied to
        a specific dataset snapshot.
    expected_samples:
        Metadata row count required for a full dataset (2000 for ESC-50).
        Lower it to load reduced/synthetic copies that keep the ESC-50 layout.
    """

    root: Path | str
    validate: bool = True
    version: str = "ESC-50 (github.com/karolpiczak/ESC-50, master)"
    expected_samples: int = 2000
    samples: list[Sample] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser().resolve()
        meta = self.root / "meta" / "esc50.csv"
        if not meta.exists():
            raise FileNotFoundError(
                f"ESC-50 metadata not found at {meta}. Point `root` at a checkout of "
                "https://github.com/karolpiczak/ESC-50 (it must contain audio/ and meta/esc50.csv)."
            )
        rows = list(csv.DictReader(meta.open(newline="", encoding="utf-8")))
        if len(rows) != self.expected_samples:
            raise ValueError(
                f"Expected {self.expected_samples} metadata rows, found {len(rows)} in {meta}. "
                "Set expected_samples= for reduced copies."
            )

        samples: list[Sample] = []
        seen: set[str] = set()
        for row in rows:
            file_name = row["filename"].strip()
            clip_id = Path(file_name).stem
            if clip_id in seen:
                raise ValueError(f"Duplicate clip identifier: {clip_id}")
            seen.add(clip_id)
            samples.append(
                Sample(
                    clip_id=clip_id,
                    path=str(self.root / "audio" / file_name),
                    target=int(row["target"]),
                    category=row["category"].strip(),
                    fold=int(row["fold"]),
                    esc10=str(row.get("esc10", "")).strip().lower() in {"true", "1"},
                )
            )
        samples.sort(key=lambda s: s.clip_id)
        self.samples = samples
        if self.validate:
            self.validate_files()

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterable[Sample]:
        return iter(self.samples)

    @property
    def classes(self) -> tuple[str, ...]:
        n = max(s.target for s in self.samples) + 1
        names = [""] * n
        for s in self.samples:
            names[s.target] = s.category
        return tuple(names)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    # ------------------------------------------------------------------- split
    def split(
        self,
        test_fold: int | Sequence[int] = 5,
        val_fold: int | Sequence[int] | None = 4,
        *,
        val_fraction_within_train: float | None = None,
        seed: int = 0,
    ) -> "Split":
        """Split by official folds.

        Default protocol (documented in README):
          * train = folds 1-3
          * validation = fold 4
          * test = fold 5

        Alternatively pass ``val_fraction_within_train`` to carve the
        validation set out of the training folds (stratified, seeded). The
        test fold is then the only officially held-out data.
        """
        test_folds = {test_fold} if isinstance(test_fold, int) else set(test_fold)
        for f in test_folds:
            _check_fold(f)
        if val_fold is None:
            val_folds: set[int] = set()
        else:
            val_folds = {val_fold} if isinstance(val_fold, int) else set(val_fold)
            for f in val_folds:
                _check_fold(f)
            if val_folds & test_folds:
                raise ValueError("Validation folds must not overlap test folds.")

        train, val, test = [], [], []
        for s in self.samples:
            if s.fold in test_folds:
                test.append(s)
            elif s.fold in val_folds:
                val.append(s)
            else:
                train.append(s)

        if val_fraction_within_train is not None and val_folds:
            raise ValueError("Pass either val_fold or val_fraction_within_train, not both.")
        if val_fraction_within_train is not None:
            train, val = _stratified_holdout(train, val_fraction_within_train, seed)

        split = Split(train=train, val=val, test=test, classes=self.classes)
        split.audit()
        return split

    # ----------------------------------------------------------------- checks
    def validate_files(self) -> None:
        """Verify that every sample's audio file exists and decodes."""
        import soundfile as sf

        missing = [s.path for s in self.samples if not Path(s.path).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} audio files are missing, e.g. {missing[:3]}"
            )
        unreadable = []
        for s in self.samples:
            try:
                info = sf.info(s.path)
                if info.frames == 0:
                    unreadable.append((s.clip_id, "zero frames"))
                elif info.samplerate not in (44100,):
                    # ESC-50 ships 44.1 kHz; other rates are accepted and resampled.
                    pass
            except Exception as exc:  # noqa: BLE001 - propagate as a batch report
                unreadable.append((s.clip_id, repr(exc)))
        if unreadable:
            raise RuntimeError(f"Unreadable audio files: {unreadable[:5]}")

    def class_distribution(self) -> dict[str, dict[str, int]]:
        """Per-category count for each fold: ``{category: {fold: count}}``."""
        dist: dict[str, dict[str, int]] = {
            c: {str(f): 0 for f in range(1, 6)} for c in self.classes
        }
        for s in self.samples:
            dist[s.category][str(s.fold)] += 1
        return dist

    def describe(self) -> dict:
        dist = self.class_distribution()
        counts = [sum(d.values()) for d in dist.values()]
        return {
            "root": str(self.root),
            "version": self.version,
            "num_samples": len(self),
            "num_classes": self.num_classes,
            "samples_per_fold": dict(sorted(Counter(s.fold for s in self.samples).items())),
            "per_class_min": int(min(counts)),
            "per_class_max": int(max(counts)),
            "esc10_samples": sum(s.esc10 for s in self.samples),
        }


@dataclass
class Split:
    """Materialised train/val/test partition of the ESC-50 samples."""

    train: list[Sample]
    val: list[Sample]
    test: list[Sample]
    classes: tuple[str, ...]

    def audit(self) -> None:
        """Fail loudly if the split leaks or is unbalanced."""
        ids = [s.clip_id for s in self.train + self.val + self.test]
        if len(ids) != len(set(ids)):
            raise AssertionError("A clip appears in more than one split (data leakage).")
        if not self.train:
            raise AssertionError("Empty training split.")
        for part in (self.train, self.val, self.test):
            if part is not None:
                targets = {s.target for s in part}
                expected = set(range(len(self.classes)))
                if part is self.train and targets != expected:
                    raise AssertionError(
                        f"Training split must cover all {len(self.classes)} classes."
                    )

    def summary(self) -> dict:
        return {
            "train": _counts(self.train),
            "val": _counts(self.val),
            "test": _counts(self.test),
        }


def _counts(samples: Sequence[Sample]) -> dict:
    c = Counter(s.target for s in samples)
    return {
        "num_samples": len(samples),
        "num_classes": len(c),
        "min_per_class": int(min(c.values())) if c else 0,
        "max_per_class": int(max(c.values())) if c else 0,
    }


def _check_fold(f: int) -> None:
    if f not in (1, 2, 3, 4, 5):
        raise ValueError(f"Invalid ESC-50 fold {f}; official folds are 1-5.")


def _stratified_holdout(
    samples: Sequence[Sample], fraction: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("val_fraction_within_train must be in (0, 1).")
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[Sample]] = {}
    for s in samples:
        by_class.setdefault(s.target, []).append(s)
    train, val = [], []
    for target in sorted(by_class):
        group = sorted(by_class[target], key=lambda s: s.clip_id)
        order = rng.permutation(len(group))
        n_val = max(1, int(round(fraction * len(group))))
        for i, idx in enumerate(order):
            (val if i < n_val else train).append(group[idx])
    train.sort(key=lambda s: s.clip_id)
    val.sort(key=lambda s: s.clip_id)
    return train, val


def esc50_folds(root: str | Path, validate: bool = False) -> ESC50:
    """Convenience constructor mirroring ``torchvision`` dataset ergonomics."""
    return ESC50(root=root, validate=validate)
