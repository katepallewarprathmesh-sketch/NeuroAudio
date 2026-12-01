#!/usr/bin/env python3
"""Screen cheap accuracy levers on one held-out fold, and record every one.

    python tools/accuracy_screen.py --variants base,mean,npc4 --epochs 40

Why a screen and not a sweep: each variant costs about ten minutes on one CPU
core here, and the point is to find which knobs move held-out accuracy before
spending a night on any of them. Every variant is trained on the same folds, with
the same encoder family, split and seed, so a difference is a difference.

Each result is appended to ``runs/accuracy_screen.json`` with the config that
produced it, so a later run adds to the table instead of overwriting it.

Protocol note, stated plainly: this is **fold 5 only**, 400 test clips, one seed.
The standard error of a single fold is about 2.4 points, so anything inside that
is not a result. The five-fold table in ``runs/folds_mc/`` remains the claim.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VARIANTS: dict[str, dict] = {
    # the shipped recipe, re-run so every row of the table is measured the same way
    "base":   {"temporal_pooling": "last", "neurons_per_channel": 8, "lr": 3e-3},
    # front ends that fit a 384 neuron / 49,152 synapse part at the shipped widths
    # (see runs/encoder_budget.json): 128 input neurons, 47,808 synapses, 338 neurons
    "pop2":   {"encoder": "population", "neurons_per_channel": 2,
               "temporal_pooling": "last", "lr": 3e-3},
    "delta":  {"encoder": "delta", "temporal_pooling": "last", "lr": 3e-3},
    "rate":   {"encoder": "rate", "temporal_pooling": "last", "lr": 3e-3},
    # average the membrane current over time instead of reading the last slice
    "mean":   {"temporal_pooling": "mean", "neurons_per_channel": 8, "lr": 3e-3},
    # half the input neurons: fewer synapses, and a coarser place code
    "npc4":   {"temporal_pooling": "last", "neurons_per_channel": 4, "lr": 3e-3},
    # both of the above
    "mean_npc4": {"temporal_pooling": "mean", "neurons_per_channel": 4, "lr": 3e-3},
    # gentler steps with a longer schedule
    "slow":   {"temporal_pooling": "mean", "neurons_per_channel": 8, "lr": 1e-3},
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/home/user/.cache/neuroaudio/esc50")
    ap.add_argument("--cache", default="/var/tmp/nc_cache")
    ap.add_argument("--out", default="runs/accuracy_screen.json")
    ap.add_argument("--variants", default="base,mean,npc4,mean_npc4,slow")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32,
                    help="32 by default: a 64 clip batch of 100 step rasters OOMs this box")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    from neuroaudio.api import AudioClassifier

    out = ROOT / args.out
    table = json.loads(out.read_text()) if out.exists() else {"variants": []}

    def audit_run_dirs(before: set[Path]) -> list[Path]:
        """Collect the run dirs this variant created.

        Each 40 epoch run writes a 300 kB checkpoint. Five variants is 1.5 MB of
        weight files nobody re-reads, and it is what pushed the workspace past its
        budget once already, so the numbers stay and the checkpoints go.
        """
        made = sorted(set((ROOT / "runs").glob("snn_*")) - before)
        for d in made:
            for weight in d.glob("*.pt"):
                weight.unlink(missing_ok=True)
            for sub in ("results",):
                for f in (d / sub).glob("*.pt"):
                    f.unlink(missing_ok=True)
        return made

    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if name not in VARIANTS:
            raise SystemExit(f"unknown variant {name}; have {sorted(VARIANTS)}")
        cfg = VARIANTS[name]
        if any(v["name"] == name and v.get("seed") == args.seed for v in table["variants"]):
            print(f"[screen] {name}: already measured, skipping", flush=True)
            continue
        print(f"[screen] {name}: {cfg}", flush=True)
        before = set((ROOT / "runs").glob("snn_*"))
        t0 = time.perf_counter()
        clf = AudioClassifier(
            architecture="snn", encoder=cfg.get("encoder", "multichannel"),
            feature="logmel",
            transform="none", hidden=(256, 128), steps=100, time_slices=4,
            neuron="lif", temporal_pooling=cfg["temporal_pooling"],
            neurons_per_channel=cfg.get("neurons_per_channel", 8), seed=args.seed,
            cache_dir=args.cache)
        clf.train(dataset="esc50", data_root=args.data, epochs=args.epochs,
                  batch_size=args.batch_size, lr=cfg["lr"],
                  patience=args.epochs, verbose=False)
        val = clf.evaluate("val", save=False, plots=False)
        test = clf.evaluate("test", save=False, plots=False)
        row = {
            "name": name, **cfg, "epochs": args.epochs, "batch_size": args.batch_size,
            "seed": args.seed, "fold": 5,
            "val_accuracy": round(float(val.accuracy), 4),
            "val_macro_f1": round(float(val.f1_macro), 4),
            "test_accuracy": round(float(test.accuracy), 4),
            "test_macro_f1": round(float(test.f1_macro), 4),
            "parameters": int(getattr(clf, "parameters", 0) or 0),
            "train_seconds": round(time.perf_counter() - t0, 1),
            "protocol": "fold 5 held out, one seed; the five fold table is the claim",
        }
        row["run_dirs"] = [d.name for d in audit_run_dirs(before)]
        table["variants"].append(row)
        out.write_text(json.dumps(table, indent=1))
        print(f"[screen] {name}: val {row['val_accuracy']} test {row['test_accuracy']} "
              f"({row['train_seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
