#!/usr/bin/env python3
"""Fold-aware training for the *matched* ANN / SNN baseline pair.

Why this script exists
----------------------
The default protocol trains on ESC-50 folds 1-3 and holds out fold 4 for model
selection. On CPU-only hardware that leaves only 1200 clips, and a spiking
network needs far more data than that to reach a useful accuracy. To get a
representative *comparison* under a CPU budget we use the standard literature
recipe for ESC-50: train on all 5 folds with 5-fold cross-validation and report
mean +/- std of the held-out accuracy over the official folds.

This script therefore trains, for each of the 5 official folds, an ANN and an
SNN on the other 4 folds and evaluates on the held-out fold. Everything else
(features, encoder ranges, normalisation) is fitted on the training folds only.
Results build up incrementally in ``runs/folds/summary.json`` so the sweep can be
interrupted and resumed.

    python tools/run_fold_experiments.py --data /home/user/data/esc50 --out runs/folds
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

from neuroaudio.api import AudioClassifier, EvalResult  # noqa: E402
from neuroaudio._core.data.dataset import ESC50  # noqa: E402

DEFAULTS = {
    "ann": {"epochs": 60, "lr": 2e-3, "batch_size": 64, "hidden": "256,128", "dropout": 0.3},
    "snn": {"epochs": 60, "lr": 3e-3, "batch_size": 64, "hidden": "256,128", "steps": 100,
            "time_slices": 4, "neurons_per_channel": 8, "transform": "none",
            "neuron": "lif", "recurrent": 0.0, "synapse_sparsity": 0.0, "temporal_pooling": "mean",
            "qat_epochs": 0, "qat_bits": 8, "sparsity_penalty": 0.0},
}


def _clean(result: EvalResult) -> dict:
    report = result.report or {}
    return {
        "accuracy": result.accuracy,
        "f1_macro": result.f1_macro,
        "precision_macro": result.precision_macro,
        "recall_macro": result.recall_macro,
        "n_samples": result.n_samples,
        "compute": report.get("compute", {}),
        "footprint": report.get("footprint", {}),
        "neuromorphic": result.neuromorphic,
    }


def train_fold(kind: str, fold: int, data_root: str, out_dir: Path, cfg: dict,
               tag_suffix: str = "") -> dict:
    tag = f"{kind}_fold{fold}{tag_suffix}"
    run_dir = out_dir / tag
    kwargs = {
        "architecture": kind,
        "hidden": tuple(int(v) for v in cfg["hidden"].split(",")),
        "run_dir": run_dir,
        "cache_dir": str(out_dir.parent / "cache"),
    }
    if kind == "snn":
        kwargs.update(
            encoder=cfg.get("encoder", "rate"),
            transform=cfg.get("transform", "none"),
            steps=cfg["steps"],
            time_slices=cfg["time_slices"],
            neurons_per_channel=cfg["neurons_per_channel"],
            neuron=cfg.get("neuron", "lif"),
            recurrent=float(cfg.get("recurrent", 0.0)),
            synapse_sparsity=float(cfg.get("synapse_sparsity", 0.0)),
            temporal_pooling=cfg.get("temporal_pooling", "mean"),
            qat_epochs=cfg.get("qat_epochs", 0),
            qat_bits=cfg.get("qat_bits", 8),
        )
    else:
        kwargs["dropout"] = cfg.get("dropout", 0.3)

    clf = AudioClassifier(**kwargs)
    ds = ESC50(data_root, validate=False)
    split = ds.split(test_fold=fold, val_fold=None, val_fraction_within_train=0.15, seed=0)
    clf.classes = ds.classes
    clf.dataset_info = {
        "name": "esc50",
        "version": ds.version,
        "splits": split.summary(),
        "protocol": {
            "test_fold": fold,
            "val_fold": None,
            "val_fraction_within_train": 0.15,
            "note": "5-fold cross-validation over the official folds",
        },
        "num_classes": ds.num_classes,
    }

    t0 = time.perf_counter()
    train_t, splits_t = clf._prepare_inputs(split, ds, fit=True)
    val_t = splits_t["val"]
    clf.model = clf._build_model(int(train_t.shape[-1]), ds.num_classes)
    if kind == "snn":
        clf.calibration = clf.model.calibrate_activity(train_t)
    from neuroaudio._core.models.training import TrainConfig, fit_ann, fit_snn

    train_cfg = TrainConfig(
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        patience=cfg["patience"] if "patience" in cfg else 12,
        seed=0,
        device="cpu",
    )
    import torch

    y_train = torch.from_numpy(np.asarray(clf._features["train"].targets, np.int64))
    y_val = torch.from_numpy(np.asarray(clf._features["val"].targets, np.int64))
    fitter = fit_ann if kind == "ann" else fit_snn
    # the activity penalty belongs to the training loop, not to the model
    from neuroaudio._core.models.sparsity import SparsityConfig

    from dataclasses import replace

    # QAT holds the pre-quantised copy of every tensor in addition to the model,
    # so it runs with a smaller minibatch to stay inside a CPU-only memory budget
    qat_batch = 32 if int(cfg.get("qat_epochs", 0) or 0) > 0 else 64
    train_cfg = replace(train_cfg,
                        sparsity=SparsityConfig(penalty=float(cfg.get("sparsity_penalty", 0.0))),
                        spike_dropout=float(cfg.get("spike_dropout", 0.0)))
    clf.history, clf.train_info = fitter(clf.model, train_t, y_train, val_t, y_val, train_cfg)

    qat_info = None
    if kind == "snn" and int(cfg.get("qat_epochs", 0) or 0) > 0:
        from neuroaudio._core.deploy.qat import QATConfig, qat_finetune

        qat_info = qat_finetune(
            clf.model, train_t, y_train, val_t, y_val,
            QATConfig(epochs=int(cfg["qat_epochs"]), bits=int(cfg.get("qat_bits", 8)),
                      batch_size=qat_batch, seed=0),
        )
    train_s = time.perf_counter() - t0
    clf._save()

    test = _clean(clf.evaluate(split="test", plots=True))
    val = _clean(clf.evaluate(split="val", plots=False))
    record = {
        "tag": tag,
        "fold": fold,
        "architecture": kind,
        "encoder": (clf.encoder_config or {}).get("encoder"),
        "config": {**cfg, "hidden": cfg["hidden"]},
        "parameters": clf.info()["parameters"],
        "train_seconds": round(train_s, 1),
        "train_info": {k: v for k, v in (clf.train_info or {}).items() if k != "config"},
        "history": clf.history,
        "calibration": clf.calibration,
        "qat": ({"train_acc_before": qat_info["train_acc_before"],
                 "train_acc_after": qat_info["train_acc_after"],
                 "val_acc_before": qat_info["val_acc_before"],
                 "val_acc_after": qat_info["val_acc_after"],
                 "best_epoch": qat_info["best_epoch"],
                 "config": qat_info["config"]} if qat_info else None),
        "split": split.summary(),
        "test": test,
        "val": val,
        "run_dir": str(run_dir),
    }
    (run_dir / "experiment.json").write_text(json.dumps(record, separators=(",", ":"), default=float))
    return record


def summarise(records: list[dict]) -> dict:
    """Mean +/- std of held-out accuracy and F1 per architecture."""
    out: dict[str, dict] = {}
    for kind in sorted({r["architecture"] for r in records}):
        rows = [r for r in records if r["architecture"] == kind]
        if not rows:
            continue
        acc = np.array([r["test"]["accuracy"] for r in rows])
        f1 = np.array([r["test"]["f1_macro"] for r in rows])
        params = np.array([r["parameters"] for r in rows])
        out[kind] = {
            "folds": [r["fold"] for r in rows],
            "n_folds": len(rows),
            "accuracy_mean": float(acc.mean()),
            "accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "f1_macro_mean": float(f1.mean()),
            "f1_macro_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
            "per_fold_accuracy": acc.tolist(),
            "parameters": int(params.mean()),
            "train_seconds_total": round(sum(r["train_seconds"] for r in rows), 1),
        }
        if kind == "snn":
            neuro = [r["test"]["neuromorphic"] for r in rows if r["test"].get("neuromorphic")]
            if neuro:
                out[kind]["mean_firing_rate"] = float(np.mean([n["mean_firing_rate"] for n in neuro]))
                out[kind]["synops_over_macs"] = float(np.mean([n["synops_over_macs"] for n in neuro]))
                out[kind]["encoder_mean_spikes_per_sample"] = float(
                    np.mean([n["encoder_mean_spikes_per_sample"] for n in neuro])
                )
    return out


def fold_table(summary: dict) -> str:
    lines = [
        "| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |",
        "|---|---|---|---|---|---|",
    ]
    for kind, s in summary.items():
        lines.append(
            f"| {kind.upper()} | {s['n_folds']} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} | "
            f"{s['f1_macro_mean']:.4f} ± {s['f1_macro_std']:.4f} | {s['parameters']:,} | "
            f"{s['train_seconds_total']:.0f} |"
        )
    lines.append("")
    lines.append("Protocol: 5-fold cross-validation over the official ESC-50 folds; in each round the "
                 "held-out fold is never used for training, model selection or encoder/normalisation fitting.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/home/user/data/esc50")
    ap.add_argument("--out", default="runs/folds")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--kinds", default="ann,snn")
    ap.add_argument("--epochs", type=int, default=0, help="override epochs for both")
    ap.add_argument("--transform", default="none", help="SNN feature front-end")
    ap.add_argument("--encoder", default="population", help="SNN encoder for the fold sweep")
    ap.add_argument("--neuron", default="lif", choices=["lif", "adaptive"])
    ap.add_argument("--recurrent", type=float, default=0.0)
    ap.add_argument("--synapse-sparsity", type=float, default=0.0)
    ap.add_argument("--temporal-pooling", default="mean", choices=["mean", "last"])
    ap.add_argument("--tag-suffix", default="", help="extra tag suffix, e.g. -mcpool")
    ap.add_argument("--qat-epochs", type=int, default=0,
                    help="quantisation-aware fine-tune epochs after training (0 = off)")
    ap.add_argument("--qat-bits", type=int, default=8)
    ap.add_argument("--sparsity-penalty", type=float, default=0.0,
                    help="L1 spike-activity penalty during training")
    ap.add_argument("--spike-dropout", type=float, default=0.0,
                    help="input spike dropout rate, applied per minibatch (0 = off)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    store = json.loads(summary_path.read_text()) if summary_path.exists() else {"runs": [], "errors": []}
    done = {r["tag"] for r in store["runs"]}

    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]

    for kind in kinds:
        cfg = dict(DEFAULTS[kind])
        cfg["encoder"] = args.encoder if kind == "snn" else None
        if kind == "snn":
            cfg["transform"] = args.transform
            cfg["neuron"] = args.neuron
            cfg["recurrent"] = args.recurrent
            cfg["synapse_sparsity"] = args.synapse_sparsity
            cfg["temporal_pooling"] = args.temporal_pooling
            cfg["qat_epochs"] = args.qat_epochs
            cfg["qat_bits"] = args.qat_bits
            cfg["sparsity_penalty"] = args.sparsity_penalty
            cfg["spike_dropout"] = args.spike_dropout
        if args.epochs:
            cfg["epochs"] = args.epochs
            cfg["patience"] = args.epochs
        for fold in folds:
            tag = f"{kind}_fold{fold}{args.tag_suffix}"
            if tag in done:
                print(f"skip {tag} (done)", flush=True)
                continue
            print(f"=== {tag} ===", flush=True)
            try:
                record = train_fold(kind, fold, args.data, out_dir, cfg, args.tag_suffix)
            except Exception as exc:  # noqa: BLE001
                print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                store["errors"].append({"tag": tag, "error": repr(exc)})
                summary_path.write_text(json.dumps(store, separators=(",", ":"), default=float))
                continue
            store["runs"].append(record)
            store["summary"] = summarise(store["runs"])
            summary_path.write_text(json.dumps(store, separators=(",", ":"), default=float))
            print(f"  {tag}: test acc {record['test']['accuracy']:.4f} "
                  f"(val {record['val']['accuracy']:.4f}) {record['train_seconds']:.0f}s", flush=True)
            (out_dir / "fold_table.md").write_text(fold_table(store["summary"]))
            print(fold_table(store["summary"]), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
