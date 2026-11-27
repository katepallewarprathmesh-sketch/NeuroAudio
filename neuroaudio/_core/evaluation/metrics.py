"""Evaluation metrics (spec §5.2).

Classification: accuracy, macro precision/recall/F1, confusion matrix, and
per-class scores. Neuromorphic + computational metrics are measured elsewhere
(``measure_*`` helpers) and merged into one report by ``build_report``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = ["ClassificationMetrics", "classification_metrics", "confusion_matrix"]


@dataclass
class ClassificationMetrics:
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

    def summary(self) -> dict:
        """JSON-serialisable headline metrics (no confusion matrix)."""
        return {
            "accuracy": round(self.accuracy, 6),
            "precision_macro": round(self.precision_macro, 6),
            "recall_macro": round(self.recall_macro, 6),
            "f1_macro": round(self.f1_macro, 6),
            "precision_weighted": round(self.precision_weighted, 6),
            "recall_weighted": round(self.recall_weighted, 6),
            "f1_weighted": round(self.f1_weighted, 6),
            "n_samples": self.n_samples,
        }


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()):
        cm[int(t), int(p)] += 1
    return cm


def classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    classes: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> ClassificationMetrics:
    from sklearn.metrics import precision_recall_fscore_support

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if num_classes is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1 if y_true.size else 0
    labels = list(range(num_classes))
    names = list(classes) if classes is not None else [str(i) for i in labels]

    accuracy = float((y_true == y_pred).mean()) if y_true.size else 0.0
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f, per_s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        names[i]: {
            "precision": float(per_p[i]),
            "recall": float(per_r[i]),
            "f1": float(per_f[i]),
            "support": int(per_s[i]),
        }
        for i in labels
    }
    return ClassificationMetrics(
        accuracy=accuracy,
        precision_macro=float(p_macro),
        recall_macro=float(r_macro),
        f1_macro=float(f_macro),
        precision_weighted=float(p_w),
        recall_weighted=float(r_w),
        f1_weighted=float(f_w),
        per_class=per_class,
        confusion=confusion_matrix(y_true, y_pred, num_classes),
        n_samples=int(y_true.size),
    )
