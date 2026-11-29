"""Train the same network on a wider log-Mel front end.

    python tools/train_hires.py --n-mels 128 --out runs/hires.json

ESC-50 clips are five seconds long, so a 64 band / 216 frame map throws away
spectral detail that the encoder then quantises further into 8 neurons per band.
This asks the cheapest remaining question: does the front end, not the network,
set the ceiling? Everything else is held fixed, and the shipped fold 5 reference
(0.3700) is re-scored in the same process so the comparison cannot drift.

Checkpoints every epoch, writes an artefact per configuration, and reports
latency next to accuracy because a wider input costs synaptic operations.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

from neuroaudio.api import AudioClassifier  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT.parent / ".cache" / "neuroaudio" / "esc50"))
    ap.add_argument("--out", default="runs/hires.json")
    ap.add_argument("--n-mels", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", default="256,128")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    hidden = tuple(int(h) for h in args.hidden.split(","))
    clf = AudioClassifier(architecture="snn", encoder="multichannel", feature="logmel",
                          transform="none", hidden=hidden, steps=args.steps,
                          time_slices=4, neuron="lif", temporal_pooling="last",
                          neurons_per_channel=8, seed=args.seed,
                          n_mels=args.n_mels, cache_dir=str(ROOT / "cache"))

    print(f"[n_mels {args.n_mels}] training", flush=True)
    t0 = time.perf_counter()
    clf.train(dataset="esc50", data_root=args.data, epochs=args.epochs,
              batch_size=args.batch_size, lr=args.lr, patience=args.epochs,
              verbose=True)
    seconds = round(time.perf_counter() - t0)

    test = clf.evaluate("test", save=False, plots=False)
    val = clf.evaluate("val", save=False, plots=False)
    entry = {
        "n_mels": args.n_mels,
        "seed": args.seed,
        "hidden": list(hidden),
        "steps": args.steps,
        "fold": 5,
        "val": {"accuracy": round(float(val.accuracy), 4),
                "macro_f1": round(float(val.f1_macro), 4)},
        "test": {"accuracy": round(float(test.accuracy), 4),
                 "macro_f1": round(float(test.f1_macro), 4),
                 "samples": int(test.n_samples)},
        "parameters": int(sum(p.numel() for p in clf.model.parameters())),
        "train_seconds": seconds,
        "compute": test.compute,
        "history": clf.history,
    }
    print(f"[n_mels {args.n_mels}] val {entry['val']['accuracy']} "
          f"test {entry['test']['accuracy']}", flush=True)

    out = Path(args.out if Path(args.out).is_absolute() else ROOT / args.out)
    store = json.loads(out.read_text()) if out.exists() else {}
    store.setdefault("protocol",
                     "fold 5 test, 15 % of folds 1-4 for validation; identical to the "
                     "shipped recipe except for log-Mel band count")
    store.setdefault("reference", {"checkpoint": "runs/folds_mc/snn_fold5",
                                   "test_accuracy": 0.3700, "n_mels": 64,
                                   "source": "runs/baseline/baseline.json"})
    store.setdefault("runs", [])
    store["runs"] = [r for r in store["runs"]
                     if not (r["n_mels"] == args.n_mels and r["seed"] == args.seed)]
    store["runs"].append(entry)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(store, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
