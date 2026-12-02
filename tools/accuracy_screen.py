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
    # the geometry Talamo's own quickstart uses: MFCC, 32 coefficients, n_mels 128,
    # n_fft 512, hop 512, 22050 Hz, an integrate and fire encoder, a max rate
    # decoder. Trained on the same fold here so the comparison is like for like.
    "talamo_qs":  {"feature": "mfcc", "n_mfcc": 32, "n_mels": 128,
                   "temporal_pooling": "last", "neurons_per_channel": 8, "lr": 3e-3},
    # the same features with Talamo's own encoder family (integrate and fire, one
    # neuron per channel) at the widest geometry that still fits the array:
    # 32 x 192 + 192 x 128 + 128 x 50 = 37,120 synapses, 370 neurons, 12 cores
    "talamo_if":  {"feature": "mfcc", "n_mfcc": 32, "n_mels": 128, "encoder": "threshold",
                   "hidden": (192, 128), "temporal_pooling": "last", "lr": 3e-3},
    # and the one that would ship: their front end geometry, our encoder, at the
    # width the array holds: 128 x 192 + 192 x 128 + 128 x 50 = 55,168 synapses
    "talamo_fit": {"feature": "mfcc", "n_mfcc": 32, "n_mels": 128,
                   "hidden": (192, 128), "temporal_pooling": "last", "lr": 3e-3},
    # both of the above
    "mean_npc4": {"temporal_pooling": "mean", "neurons_per_channel": 4, "lr": 3e-3},
    # gentler steps with a longer schedule
    "slow":   {"temporal_pooling": "mean", "neurons_per_channel": 8, "lr": 1e-3},
    # width, now that the loss curve says the ceiling is capacity and not tuning:
    # every run above sat at train 0.66 / val 0.46 with val loss flat for 15 epochs
    "wide512":  {"temporal_pooling": "last", "neurons_per_channel": 8, "lr": 3e-3,
                 "hidden": (512, 256)},
    "wide512d": {"temporal_pooling": "last", "neurons_per_channel": 8, "lr": 3e-3,
                 "hidden": (512, 256), "dropout": 0.3},
    # width plus the encoder that fits the array, the combination that would ship
    "pop2_wide512": {"encoder": "population", "neurons_per_channel": 2,
                     "temporal_pooling": "last", "lr": 3e-3, "hidden": (512, 256)},
    # leverage rather than more parameters. The shipped run never overfits (train 0.66,
    # val 0.46, val loss still falling), so the levers worth trying are the ones that
    # make the training set look bigger, not the ones that add capacity.
    #
    # onset_contrast is the same front end Innatera's temporal contrast stage applies
    # before an integrate and fire layer: positive onsets plus a local contrast band
    "onset_contrast": {"transform": "onset_contrast", "temporal_pooling": "last",
                       "neurons_per_channel": 8, "lr": 3e-3},
    # re-drop spikes per batch: a binary raster has no other cheap axis to augment on
    "spikedrop":      {"spike_dropout": 0.2, "temporal_pooling": "last",
                       "neurons_per_channel": 8, "lr": 3e-3},
    # softer targets on 1200 training clips
    "smooth":         {"label_smoothing": 0.1, "temporal_pooling": "last",
                       "neurons_per_channel": 8, "lr": 3e-3},
    # the three small wins together, which is what would ship if the encoder did not
    # have to fit the array (it does not at four neurons per band; see the budget file)
    "combo":          {"neurons_per_channel": 4, "temporal_pooling": "last", "lr": 3e-3,
                       "spike_dropout": 0.2, "label_smoothing": 0.1},
    # the only front end that fits the part, with the two levers that worked on the
    # encoder that does not fit it: this is the number that would actually ship
    "pop2_plus":      {"encoder": "population", "neurons_per_channel": 2,
                       "temporal_pooling": "last", "lr": 3e-3,
                       "spike_dropout": 0.2, "label_smoothing": 0.1},
    # trained at the size the array actually holds: (192, 96) with the shipped
    # 8 per band encoder is 338 neurons, 47,808 synapses, 11 of 12 cores. Shrinking
    # trained weights into it scores at chance (runs/pulsar_fit_mc_fold5.json), so
    # this is the only way to learn what fitting costs.
    "fit192":         {"hidden": (192, 96), "temporal_pooling": "last",
                       "neurons_per_channel": 8, "lr": 3e-3},
    # the same size, with the front ends the array can actually hold
    # (runs/encoder_budget.json: 47,808 and 35,520 synapses against 49,152)
    "fit192_pop2":    {"hidden": (192, 96), "encoder": "population",
                       "neurons_per_channel": 2, "temporal_pooling": "last", "lr": 3e-3},
    "fit192_rate":    {"hidden": (192, 96), "encoder": "rate",
                       "temporal_pooling": "last", "lr": 3e-3},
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
            feature=cfg.get("feature", "logmel"), n_mfcc=cfg.get("n_mfcc", 40),
            n_mels=cfg.get("n_mels", 64),
            transform=cfg.get("transform", "none"),
            hidden=tuple(cfg.get("hidden", (256, 128))), steps=100,
            time_slices=4,
            dropout=cfg.get("dropout"), neuron="lif",
            temporal_pooling=cfg["temporal_pooling"],
            neurons_per_channel=cfg.get("neurons_per_channel", 8), seed=args.seed,
            cache_dir=args.cache)
        clf.train(dataset="esc50", data_root=args.data, epochs=args.epochs,
                  batch_size=args.batch_size, lr=cfg["lr"],
                  patience=args.epochs, verbose=False,
                  **{k: cfg[k] for k in ("spike_dropout", "label_smoothing") if k in cfg})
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
