"""Reproducible ESC-50 experiments for the NeuroAudio report (CPU budget).

Runs the documented comparison and writes every artefact under ``runs/``:

* ``runs/<tag>/``            checkpoint + manifest + per-split reports/plots
* ``runs/summary.json``      all metrics in one machine-readable file
* ``runs/comparison.md``     ANN vs SNN and encoder-vs-encoder table
* ``runs/neurobench.json``   NeuroBench-style records for the benchmark export
* ``runs/streaming.json``    windowed-inference stability/latency measurements

Usage::

    python tools/run_experiments.py --data /home/user/data/esc50 --out runs
    python tools/run_experiments.py --quick        # smoke subset (2 epochs)

Everything is seeded; the split is the official ESC-50 protocol
(train = folds 1-3, val = fold 4, test = fold 5) recorded in each manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroaudio.api import AudioClassifier  # noqa: E402
from neuroaudio._core.export.neurobench import export_results  # noqa: E402


def _clean(result) -> dict:
    """EvalResult -> JSON-serialisable dict."""
    report = result.report or {}
    out = {
        "accuracy": result.accuracy,
        "f1_macro": result.f1_macro,
        "precision_macro": result.precision_macro,
        "recall_macro": result.recall_macro,
        "n_samples": result.n_samples,
        "compute": report.get("compute", {}),
        "footprint": report.get("footprint", {}),
        "neuromorphic": result.neuromorphic,
        "per_class": result.per_class,
        "confusion": report.get("confusion"),
    }
    return out


def run_one(cfg: dict, data_root: str, out_dir: Path, verbose: bool = True) -> dict:
    """Train + evaluate one model configuration; returns its metrics block."""
    tag = cfg["tag"]
    run_dir = out_dir / tag
    kw = dict(cfg.get("model_kwargs", {}))
    clf = AudioClassifier(run_dir=run_dir, cache_dir=str(out_dir.parent / "cache"), **kw)
    t0 = time.perf_counter()
    clf.train(
        dataset="esc50",
        data_root=data_root,
        epochs=cfg["epochs"],
        batch_size=cfg.get("batch_size", 64),
        lr=cfg["lr"],
        patience=cfg.get("patience", cfg["epochs"]),
        verbose=verbose,
    )
    train_s = time.perf_counter() - t0
    results = clf.evaluate_all(plots=True)
    record = {
        "tag": tag,
        "architecture": clf.architecture,
        "encoder": (clf.encoder_config or {}).get("encoder"),
        "config": {
            "model_kwargs": kw,
            "epochs": cfg["epochs"],
            "lr": cfg["lr"],
            "batch_size": cfg.get("batch_size", 64),
            "patience": cfg.get("patience", cfg["epochs"]),
        },
        "parameters": clf.info()["parameters"],
        "train_seconds": round(train_s, 1),
        "history": clf.history,
        "train_info": {k: v for k, v in (clf.train_info or {}).items() if k != "config"},
        "calibration": clf.calibration,
        "splits": {name: _clean(res) for name, res in results.items()},
        "run_dir": str(run_dir),
    }
    (run_dir / "experiment.json").write_text(json.dumps(record, separators=(",", ":"), default=float))
    if verbose:
        print(
            f"  {tag}: test acc {record['splits']['test']['accuracy']:.4f} | "
            f"val acc {record['splits']['val']['accuracy']:.4f} | {train_s:.0f}s",
            flush=True,
        )
    return record


def stream_probe(clf: AudioClassifier, data_root: Path, n_clips: int = 8, window_s: float = 2.0) -> dict:
    """Windowed inference over a few test clips (stability + latency)."""
    ds = clf.info()  # noqa: F841  (keeps the API symmetric)
    import csv

    rows = list(csv.DictReader((data_root / "meta" / "esc50.csv").open(newline="")))
    test_rows = [r for r in rows if r["fold"] == "5"][:n_clips]
    out = []
    for row in test_rows:
        path = data_root / "audio" / row["filename"]
        res = clf.stream(path, window_s=window_s, overlap=0.5)
        label, share = res.consensus()
        out.append(
            {
                "file": row["filename"],
                "true_label": row["category"],
                "consensus": label,
                "vote_share": round(share, 3),
                "stability": round(res.stability(), 3),
                "correct": label == row["category"],
                **res.summary()["latency"],
            }
        )
    agree = np.mean([o["correct"] for o in out]) if out else float("nan")
    return {
        "window_s": window_s,
        "overlap": 0.5,
        "clips": out,
        "mean_stability": round(float(np.mean([o["stability"] for o in out])), 3),
        "consensus_accuracy": round(float(agree), 3),
    }


def comparison_table(records: list[dict]) -> str:
    """ANN vs SNN and encoder vs encoder, one row per run (test split)."""

    def fmt(v, nd=3, dash="n/a"):
        if v is None:
            return dash
        if isinstance(v, float):
            if v != v:
                return dash
            if abs(v) >= 1000:
                return f"{v:,.0f}"
            return f"{v:.{nd}f}"
        return str(v)

    header = (
        "| run | arch | encoder | params | val acc | **test acc** | macro F1 | "
        "spikes/sample | mean FR | SynOps | SynOps/MACs | infer ms/sample | train s |"
    )
    lines = [header, "|" + "---|" * 14]
    for r in sorted(records, key=lambda x: x["tag"]):
        test = r["splits"]["test"]
        val = r["splits"]["val"]
        neuro = test.get("neuromorphic") or {}
        enc_spikes = neuro.get("encoder_mean_spikes_per_sample")
        lines.append(
            "| "
            + " | ".join(
                [
                    r["tag"],
                    r["architecture"],
                    fmt(r.get("encoder")),
                    fmt(r.get("parameters"), 0),
                    fmt(val["accuracy"]),
                    f"**{fmt(test['accuracy'])}**",
                    fmt(test["f1_macro"]),
                    fmt(enc_spikes, 0),
                    fmt(neuro.get("mean_firing_rate", None), 4),
                    fmt(neuro.get("synops", None), 0),
                    fmt(neuro.get("synops_over_macs", None)),
                    fmt(test["compute"]["inference_latency"]["mean_ms"], 3),
                    fmt(r.get("train_seconds"), 0),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        "Notes: split = official ESC-50 protocol (train folds 1-3 / val fold 4 / test fold 5). "
        "Spike counts, firing rates and SynOps are activity counters. Inference latency is "
        "model only, features and spike encoding excluded."
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/home/user/data/esc50")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--quick", action="store_true", help="2 epochs, 3 configs (smoke)")
    ap.add_argument("--only", default="", help="comma-separated tags to run")
    ap.add_argument("--skip-seeds", action="store_true")
    ap.add_argument("--skip-streaming", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.data
    epochs = 2 if args.quick else 20
    seed_epochs = 2 if args.quick else 10
    hidden = (128, 64) if not args.quick else (64,)

    configs: list[dict] = [
        {
            "tag": "ann_logmel",
            "epochs": epochs,
            "lr": 1e-3,
            "model_kwargs": {"architecture": "ann", "feature": "logmel", "hidden": hidden},
        },
        {
            "tag": "snn_rate",
            "epochs": epochs,
            "lr": 3e-3,
            "model_kwargs": {
                "architecture": "snn", "encoder": "rate", "feature": "logmel",
                "hidden": hidden, "steps": 50, "time_slices": 4,
            },
        },
        {
            "tag": "snn_latency",
            "epochs": epochs,
            "lr": 3e-3,
            "model_kwargs": {
                "architecture": "snn", "encoder": "latency", "feature": "logmel",
                "hidden": hidden, "steps": 50, "time_slices": 4, "neurons_per_channel": 8,
            },
        },
        {
            "tag": "snn_population",
            "epochs": epochs,
            "lr": 3e-3,
            "model_kwargs": {
                "architecture": "snn", "encoder": "population", "feature": "logmel",
                "hidden": hidden, "steps": 50, "time_slices": 4, "neurons_per_channel": 8,
            },
        },
        {
            "tag": "snn_threshold",
            "epochs": epochs,
            "lr": 3e-3,
            "model_kwargs": {
                "architecture": "snn", "encoder": "threshold", "feature": "logmel",
                "hidden": hidden, "steps": 50, "time_slices": 4,
            },
        },
        {
            "tag": "snn_delta",
            "epochs": epochs,
            "lr": 3e-3,
            "model_kwargs": {
                "architecture": "snn", "encoder": "delta", "feature": "logmel",
                "hidden": hidden, "steps": 50, "time_slices": 4,
            },
        },
    ]
    if args.quick:
        configs = configs[:2]
    if args.only:
        wanted = {t.strip() for t in args.only.split(",") if t.strip()}
        configs = [c for c in configs if c["tag"] in wanted]

    seed_configs: list[dict] = []
    if not args.skip_seeds:
        for seed in (1, 2):
            seed_configs += [
                {
                    "tag": f"ann_logmel_seed{seed}",
                    "epochs": seed_epochs,
                    "lr": 1e-3,
                    "model_kwargs": {"architecture": "ann", "feature": "logmel", "hidden": hidden, "seed": seed},
                },
                {
                    "tag": f"snn_rate_seed{seed}",
                    "epochs": seed_epochs,
                    "lr": 3e-3,
                    "model_kwargs": {
                        "architecture": "snn", "encoder": "rate", "feature": "logmel",
                        "hidden": hidden, "steps": 50, "time_slices": 4, "seed": seed,
                    },
                },
            ]

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"runs": [], "errors": []}
    done = {r["tag"] for r in summary["runs"]}

    for cfg in configs + seed_configs:
        if cfg["tag"] in done:
            print(f"skip {cfg['tag']} (already done)", flush=True)
            continue
        print(f"=== {cfg['tag']} ===", flush=True)
        try:
            record = run_one(cfg, data_root, out_dir)
        except Exception as exc:  # noqa: BLE001 - a failed config must not kill the sweep
            print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            summary["errors"].append({"tag": cfg["tag"], "error": repr(exc)})
            summary_path.write_text(json.dumps(summary, separators=(",", ":"), default=float))
            continue
        summary["runs"].append(record)
        summary_path.write_text(json.dumps(summary, separators=(",", ":"), default=float))

    # ---- streaming probe with the primary SNN and the ANN
    streaming: dict = {}
    if not args.skip_streaming:
        for tag in ("ann_logmel", "snn_rate"):
            run_dir = out_dir / tag
            if not (run_dir / "manifest.json").exists():
                continue
            print(f"=== streaming {tag} ===", flush=True)
            try:
                clf = AudioClassifier.load(run_dir)
                streaming[tag] = stream_probe(clf, Path(data_root), n_clips=6)
            except Exception as exc:  # noqa: BLE001
                streaming[tag] = {"error": repr(exc)}
        (out_dir / "streaming.json").write_text(json.dumps(streaming, separators=(",", ":"), default=float))

    # ---- NeuroBench export + comparison table
    if summary["runs"]:
        try:
            export_results(summary["runs"], out_dir / "neurobench.json")
        except Exception as exc:  # noqa: BLE001
            print(f"neurobench export failed: {exc}", file=sys.stderr)
        try:
            md = comparison_table(summary["runs"])
            (out_dir / "comparison.md").write_text(md)
            print(md)
        except Exception as exc:  # noqa: BLE001
            print(f"comparison table failed: {exc}", file=sys.stderr)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
