#!/usr/bin/env python3
"""Probe whether accuracy is limited by the input representation or by the network.

    python tools/feature_probe.py --arms mel64_mel128_hop256

Why this exists: the spiking network loses to nothing on the same inputs (it beats
the dense ANN baseline by 15 points at equal features), so the question that decides
where the next month goes is whether the 64 band, 100 step log-Mel raster is the
bottleneck. A dense ANN on the same raster answers it cheaply: it trains in about
40 s on one core, so a feature change can be priced before any spiking run pays for
it. The ANN number is the probe, not the product: the spiking model is the model
that ships.

Every arm is appended to ``runs/feature_probe.json`` with fold 5 held out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARMS: dict[str, dict] = {
    # what ships: 64 mel bands, 5 s, hop 512 -> 100 time bins at the encoder
    "mel64":        {"n_mels": 64, "hop_length": 512, "n_fft": 512},
    # more frequency detail
    "mel128":       {"n_mels": 128, "hop_length": 512, "n_fft": 1024},
    # more time detail: half the hop, twice the frames
    "hop256":       {"n_mels": 64, "hop_length": 256, "n_fft": 512},
    # both
    "mel128_hop256": {"n_mels": 128, "hop_length": 256, "n_fft": 1024},
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/var/tmp/esc50")
    ap.add_argument("--cache", default="/var/tmp/nc_cache")
    ap.add_argument("--arms", default="mel64,mel128,hop256")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="runs/feature_probe.json")
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    from neuroaudio._core.data.dataset import ESC50
    from neuroaudio._core.models.training import TrainConfig, fit_ann
    from neuroaudio.api import AudioClassifier

    out = ROOT / args.out
    table = json.loads(out.read_text()) if out.exists() else {"arms": []}
    done = {a["arm"] for a in table["arms"]}
    ds = ESC50(args.data)

    for name in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if name in done:
            print(f"[probe] {name}: already measured", flush=True)
            continue
        cfg = ARMS[name]
        t0 = time.perf_counter()
        clf = AudioClassifier(architecture="ann", encoder="rate", hidden=(256, 128),
                              cache_dir=args.cache, run_dir=f"/var/tmp/probe_{name}", **cfg)
        split = ds.split(test_fold=5, val_fold=4)
        train_t, splits = clf._prepare_inputs(split, ds, fit=True)
        clf.model = clf._build_model(int(train_t.shape[-1]), ds.num_classes)
        clf.classes = list(ds.classes)
        y_tr = torch.from_numpy(np.asarray(clf._features["train"].targets, np.int64))
        y_va = torch.from_numpy(np.asarray(clf._features["val"].targets, np.int64))
        tc = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=2e-3,
                         patience=args.epochs, seed=0, device="cpu")
        clf.history, clf.train_info = fit_ann(clf.model, train_t, y_tr, splits["val"], y_va, tc)
        val = float(clf.evaluate("val", save=False, plots=False).accuracy)
        test = float(clf.evaluate("test", save=False, plots=False).accuracy)
        row = {"arm": name, **cfg, "epochs": args.epochs, "fold": 5,
               "ann_val_accuracy": round(val, 4), "ann_test_accuracy": round(test, 4),
               "input_width": int(train_t.shape[-1]),
               "seconds": round(time.perf_counter() - t0),
               "protocol": "dense ANN on the same raster; fold 5 held out, one seed"}
        table["arms"] = [a for a in table["arms"] if a["arm"] != name] + [row]
        out.write_text(json.dumps(table, indent=1))
        print(f"[probe] {name}: val {row['ann_val_accuracy']} test "
              f"{row['ann_test_accuracy']} width {row['input_width']} "
              f"({row['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
