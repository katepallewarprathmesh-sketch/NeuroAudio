"""Result export for NeuroBench-style consumption (spec §5.2, §9 phase 10).

NeuroBench (https://github.com/NeuroBench/neurobench) standardises *what* to
measure for neuromorphic benchmarks. This module does not depend on the
package; it exports one JSON record per model in the field names NeuroBench
reports, plus an optional drop-in adapter that adds ``__call__``-style access.

    from neuroaudio._core.export.neurobench import export_results
    export_results({"ann": ann_report, "snn": snn_report}, "results/report.json")
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

__all__ = ["to_neurobench_record", "export_results", "NeuroBenchAdapter"]

#: field mapping: neuroaudio report path -> NeuroBench-style key
_FIELD_MAP = {
    "classification.accuracy": "accuracy",
    "classification.f1_macro": "macro_f1",
    "classification.precision_macro": "macro_precision",
    "classification.recall_macro": "macro_recall",
    "footprint.parameters": "model_parameters",
    "footprint.weight_mb": "model_footprint_mb",
    "compute.inference_latency.mean_ms": "inference_latency_ms",
    "neuromorphic.synops": "synaptic_operations",
    "neuromorphic.total_spikes": "total_spikes",
    "neuromorphic.mean_firing_rate": "firing_rate",
    "neuromorphic.neuron_updates": "neuron_updates",
}


def _dig(d: dict, path: str) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _as_report(record: dict) -> dict:
    """Normalise an experiment record into the per-run report shape."""
    if "classification" in record and "compute" in record:
        return record
    test = (record.get("splits") or {}).get("test", {})
    return {
        "architecture": record.get("architecture"),
        "encoder": record.get("encoder"),
        "dataset": {"name": "esc50", "split": "test",
                    "test": record.get("dataset", {}).get("splits", {})
                    if isinstance(record.get("dataset"), dict) else {}},
        "classification": {
            "accuracy": test.get("accuracy"),
            "f1_macro": test.get("f1_macro"),
            "precision_macro": test.get("precision_macro"),
            "recall_macro": test.get("recall_macro"),
        },
        "footprint": test.get("footprint", {}),
        "compute": test.get("compute", {}),
        "neuromorphic": test.get("neuromorphic", {}),
    }


def to_neurobench_record(report: dict) -> dict:
    """Flatten one experiment report into NeuroBench-compatible keys."""
    record = {
        "model": report.get("architecture"),
        "encoder": report.get("encoder"),
        "dataset": report.get("dataset", {}).get("name", "esc50"),
        "split": report.get("dataset", {}).get("test", {}),
    }
    for src, dst in _FIELD_MAP.items():
        record[dst] = _dig(report, src)
    record["measured"] = {
        "platform": report.get("compute", {}).get("platform"),
        "profiled_on": "pre-extracted features (preprocessing excluded)",
        "energy": None,  # never claimed without hardware / an estimation model
        "notes": report.get("compute", {}).get("notes", ""),
    }
    return record


def export_results(reports, path: str | Path) -> Path:
    """Write a NeuroBench-style JSON file for several named reports.

    ``reports`` is either a ``{name: report}`` mapping or a list of experiment
    records that carry a ``tag`` and a per-split ``splits`` block (the shape
    produced by ``tools/run_experiments.py``).
    """
    if isinstance(reports, dict):
        items = list(reports.items())
    else:
        items = [(r.get("tag", f"run{i}"), r) for i, r in enumerate(reports)]
    payload = {
        "format": "neurobench-compatible",
        "version": 1,
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": {name: to_neurobench_record(_as_report(r)) for name, r in items},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path


class NeuroBenchAdapter:
    """Thin wrapper exposing a trained classifier as a NeuroBench-style model.

    ``adapter(data)`` accepts a batch of pre-extracted *features* and returns
    logits; ``adapter.name`` / ``adapter.connection_requirements`` follow the
    naming NeuroBench uses for static vs recurrent models.
    """

    def __init__(self, classifier, name: str | None = None) -> None:
        import torch

        self.classifier = classifier
        self.name = name or classifier.architecture
        self.connection_requirements = {
            "type": "recurrent" if classifier.architecture == "snn" else "feedforward",
            "dense": True,
        }
        self._torch = torch

    def __call__(self, features_or_spikes):
        torch = self._torch
        x = features_or_spikes
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)
        if self.classifier.architecture == "snn" and x.dim() == 3:
            return self.classifier.model(x)
        with torch.no_grad():
            if x.dim() == 2:
                x = x[None]
            return self.classifier.model(x)

    def static_metrics(self) -> dict:
        return dict(self.classifier.metrics or {})
