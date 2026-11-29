"""Per-class analysis and multi-seed summaries (pure functions, synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from tools.class_analysis import analyse


CLASSES = ("a", "b", "c")


def _probs_from_predictions(pred, confidence=0.8):
    probs = np.full((len(pred), 3), (1 - confidence) / 2)
    probs[np.arange(len(pred)), pred] = confidence
    return probs


def test_analyse_counts_precision_recall_and_confusions():
    labels = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 1, 2])       # one a->b error, one a correct, two b correct, c->b
    doc = analyse(_probs_from_predictions(pred), labels, CLASSES, fold=5)

    assert doc["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    a = doc["per_class"]["a"]
    assert a["support"] == 2 and a["recall"] == 0.5 and a["precision"] == 1.0
    assert a["top_confusions"] == {"b": 1}
    b = doc["per_class"]["b"]
    assert b["recall"] == 1.0
    c = doc["per_class"]["c"]
    assert c["recall"] == 0.5     # one of the two c clips is found, the other is predicted b
    assert {"true": "c", "predicted": "b", "count": 1} in doc["worst_confusion_pairs"]


def test_analyse_ranks_worst_classes_first():
    labels = np.array([0, 0, 1, 1])
    pred = np.array([0, 0, 1, 0])             # class 0 perfect, class 1 half
    doc = analyse(_probs_from_predictions(pred), labels, CLASSES, fold=5)
    worst = doc["worst_f1"][0]
    assert worst["class"] in {"b", "c"}       # zero-support classes rank at the bottom too


def test_analyse_reports_confidence_of_errors():
    labels = np.array([0, 0])
    pred = np.array([1, 1])
    probs = _probs_from_predictions(pred, confidence=0.9)
    doc = analyse(probs, labels, CLASSES, fold=5)
    assert doc["per_class"]["a"]["mean_confidence_wrong"] == pytest.approx(0.9, abs=1e-6)
    assert doc["per_class"]["a"]["mean_confidence_correct"] is None


def test_seed_summary_means_and_spread():
    from tools.seed_sweep import summarise

    rows = [
        {"variant": "v", "seed": 0, "test": 0.30, "rate": 0.2},
        {"variant": "v", "seed": 1, "test": 0.34, "rate": 0.22},
        {"variant": "w", "seed": 0, "test": 0.40, "rate": 0.25},
    ]
    doc = summarise(rows)
    assert doc["v"]["seeds"] == 2
    assert doc["v"]["test_mean"] == pytest.approx(0.32, abs=1e-6)
    assert doc["v"]["test_std"] == pytest.approx(0.0283, abs=1e-3)
    assert doc["w"]["test_std"] == 0.0
