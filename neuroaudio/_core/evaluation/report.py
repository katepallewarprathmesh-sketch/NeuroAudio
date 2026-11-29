"""Report assembly: one JSON artefact per run plus optional plots.

A report bundles everything needed to reproduce and compare a run: dataset
identity, split sizes, feature/encoder/model configs, training history,
classification metrics, computational metrics, neuromorphic metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["save_report", "plot_confusion", "plot_training", "compare_markdown"]


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def save_report(report: dict, path: str | Path) -> Path:
    """Write a machine-read evidence file.

    Compact on purpose: these files are parsed, not read by a human, and
    indentation tripled their size on disk and in version control. Use
    ``save_report(report, path, indent=2)`` when a diff has to be readable.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), default=float, separators=(",", ":")))
    return path


def plot_confusion(confusion: np.ndarray, classes: list[str], path: str | Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - optional dependency
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(confusion, float)
    row = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cmn, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_training(history: dict[str, list[float]], title: str, path: str | Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(history["train_loss"], label="train")
    if any(not np.isnan(v) for v in history.get("val_loss", [])):
        a1.plot(history["val_loss"], label="val")
    a1.set_xlabel("epoch")
    a1.set_ylabel("cross-entropy")
    a1.legend()
    a1.set_title(f"{title}: loss")
    a2.plot(history["train_acc"], label="train")
    if any(not np.isnan(v) for v in history.get("val_acc", [])):
        a2.plot(history["val_acc"], label="val")
    a2.set_xlabel("epoch")
    a2.set_ylabel("accuracy")
    a2.legend()
    a2.set_title(f"{title}: accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def compare_markdown(reports: dict[str, dict]) -> str:
    """A compact ANN-vs-SNN comparison table in Markdown."""

    def g(report, *keys, default=float("nan")):
        cur: Any = report
        for k in keys:
            if not isinstance(cur, dict) or k not in cur or cur[k] is None:
                return default
            cur = cur[k]
        return cur

    def fmt(v, nd=3):
        if isinstance(v, float):
            if np.isnan(v):
                return "n/a"
            if abs(v) >= 1000:
                return f"{v:,.0f}"
            return f"{v:.{nd}f}"
        return str(v)

    rows = [
        ("Architecture", lambda r: g(r, "architecture", default="n/a")),
        ("Encoder", lambda r: g(r, "encoder", default="n/a")),
        ("Parameters", lambda r: fmt(g(r, "footprint", "parameters"))),
        ("Weight footprint (MB)", lambda r: fmt(g(r, "footprint", "weight_mb"))),
        ("Test accuracy", lambda r: fmt(g(r, "classification", "accuracy"))),
        ("Macro F1", lambda r: fmt(g(r, "classification", "f1_macro"))),
        ("Inference latency p50 (ms)", lambda r: fmt(g(r, "compute", "inference_latency", "p50_ms"))),
        ("Total spikes", lambda r: fmt(g(r, "neuromorphic", "total_spikes"))),
        ("Mean firing rate", lambda r: fmt(g(r, "neuromorphic", "mean_firing_rate", default=float("nan")), 4)),
        ("SynOps", lambda r: fmt(g(r, "neuromorphic", "synops"))),
        ("ANN-equivalent MACs", lambda r: fmt(g(r, "neuromorphic", "ann_equivalent_macs"))),
        ("SynOps / MACs", lambda r: fmt(g(r, "neuromorphic", "synops_over_macs"))),
    ]
    names = list(reports)
    lines = ["| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for label, fn in rows:
        lines.append("| " + label + " | " + " | ".join(fn(reports[n]) for n in names) + " |")
    return "\n".join(lines) + "\n"
