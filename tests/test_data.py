"""Dataset interface: loading, identifiers, fold splits, leakage guarantees."""

from __future__ import annotations

import pytest

from neuroaudio._core.data.dataset import DEFAULT_ESC50_CLASSES, ESC50


def test_loads_samples_with_stable_ids(mini_esc50):
    ds = ESC50(mini_esc50, expected_samples=60)
    assert len(ds) == 60
    assert ds.num_classes == 4
    ids = [s.clip_id for s in ds]
    assert len(ids) == len(set(ids))
    assert all(s.category for s in ds)


def test_official_fold_split(mini_esc50):
    ds = ESC50(mini_esc50, expected_samples=60)
    split = ds.split(test_fold=5, val_fold=4)
    assert len(split.train) == 36
    assert len(split.val) == 12
    assert len(split.test) == 12
    assert all(s.fold == 5 for s in split.test)
    assert all(s.fold == 4 for s in split.val)
    assert split.summary()["train"]["num_classes"] == 4


def test_no_leakage_between_splits(mini_esc50):
    ds = ESC50(mini_esc50, expected_samples=60)
    split = ds.split(test_fold=5, val_fold=4)
    ids = [s.clip_id for s in split.train + split.val + split.test]
    assert len(ids) == len(set(ids))


def test_val_fraction_within_train_is_stratified(mini_esc50):
    ds = ESC50(mini_esc50, expected_samples=60)
    split = ds.split(test_fold=5, val_fold=None, val_fraction_within_train=0.2, seed=1)
    assert len(split.test) == 12
    assert len(split.val) > 0
    per_class = {t: 0 for t in range(4)}
    for s in split.val:
        per_class[s.target] += 1
    assert all(v >= 1 for v in per_class.values())


def test_rejects_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        ESC50(tmp_path)


def test_wrong_row_count_fails(mini_esc50):
    with pytest.raises(ValueError):
        ESC50(mini_esc50)  # default expects 2000


def test_real_esc50_if_present(esc50_root):
    ds = ESC50(esc50_root, validate=False)
    assert len(ds) == 2000
    assert ds.classes == DEFAULT_ESC50_CLASSES
    split = ds.split()
    assert len(split.train) == 1200 and len(split.val) == 400 and len(split.test) == 400
    dist = ds.class_distribution()
    assert all(sum(d.values()) == 40 for d in dist.values())
