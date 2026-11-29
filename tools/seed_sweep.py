"""Multi-seed validation of a configuration (fold 5 held out, fold 4 validation).

    python tools/seed_sweep.py --data ../data/esc50 --out runs/seeds.json \
        --seeds 0,1,2 --variants baseline,multichannel+pooling

Reports mean ± std over seeds for each variant, so a single lucky run cannot be
mistaken for a real gain.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

from neuroaudio._core.data.dataset import ESC50  # noqa: E402
from neuroaudio._core.encoding.encoders import build_encoder  # noqa: E402
from neuroaudio._core.models.snn import SNNConfig, SNNModel  # noqa: E402
from neuroaudio._core.models.sparsity import activity_report  # noqa: E402

VARIANTS = {
    "baseline": {"encoder": "population", "temporal_pooling": "mean"},
    "multichannel": {"encoder": "multichannel", "temporal_pooling": "mean"},
    "multichannel+pooling": {"encoder": "multichannel", "temporal_pooling": "last"},
}


def _features(data: Path):
    cache = Path("/tmp/seed_feats.npz")
    ds = ESC50(data, validate=False)
    split = ds.split(test_fold=5, val_fold=4, seed=0)
    if cache.exists():
        z = np.load(cache)
        feats = {k: z[k] for k in ("train", "val", "test")}
    else:
        from neuroaudio._core.audio.features import build_extractor
        from neuroaudio._core.audio.preprocessing import preprocess

        extractor = build_extractor({"kind": "logmel", "n_mels": 64})
        feats = {
            k: np.stack([extractor.extract_waveform(preprocess(c.path, sample_rate=22050, duration=5.0))
                         for c in getattr(split, k)])
            for k in ("train", "val", "test")
        }
        np.savez(cache, **feats)
    labels = {k: torch.tensor([c.target for c in getattr(split, k)]) for k in feats}
    return feats, labels


def run_variant(name: str, cfg: dict, feats, labels, seed: int, epochs: int, hidden, steps: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    encoder = build_encoder({"encoder": cfg["encoder"], "steps": steps, "neurons_per_channel": 8})
    encoder.fit(feats["train"])
    spikes = {k: torch.from_numpy(encoder.encode(v).astype(np.float32)) for k, v in feats.items()}
    model = SNNModel(SNNConfig(input_dim=spikes["train"].shape[2], num_classes=50, hidden=hidden,
                               time_slices=1, temporal_pooling=cfg["temporal_pooling"]))
    model.calibrate_activity(spikes["train"][:64])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)
    best = {"val": -1.0, "test": 0.0, "rate": 0.0}
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(labels["train"]), generator=gen)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            out = model(spikes["train"][idx], return_output=True)
            loss = F.cross_entropy(out.logits, labels["train"][idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = float((model(spikes["val"]).argmax(1) == labels["val"]).float().mean())
            if val > best["val"]:
                out = model(spikes["test"], return_output=True)
                best = {
                    "val": val,
                    "test": float((out.logits.argmax(1) == labels["test"]).float().mean()),
                    "rate": activity_report(out)["firing_rate"],
                }
    return {"variant": name, "seed": seed, **best, "seconds": round(time.time() - t0)}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in {r["variant"] for r in rows}:
        vals = [r["test"] for r in rows if r["variant"] == name]
        out[name] = {
            "seeds": len(vals),
            "test_mean": round(float(np.mean(vals)), 4),
            "test_std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "test_values": [round(v, 4) for v in vals],
            "firing_rate_mean": round(float(np.mean([r["rate"] for r in rows if r["variant"] == name])), 4),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/seeds.json")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="baseline,multichannel+pooling")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", default="256,128")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args(argv)

    feats, labels = _features(Path(args.data))
    hidden = tuple(int(v) for v in args.hidden.split(","))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_path = Path(args.out)
    store = json.loads(out_path.read_text()) if out_path.exists() else {"runs": []}
    done = {(r["variant"], r["seed"]) for r in store["runs"]}

    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        cfg = VARIANTS[name]
        for seed in seeds:
            if (name, seed) in done:
                print(f"skip {name} seed {seed}", flush=True)
                continue
            row = run_variant(name, cfg, feats, labels, seed, args.epochs, hidden, args.steps)
            print(row, flush=True)
            store["runs"].append(row)
            store["summary"] = summarise(store["runs"])
            store["protocol"] = {"dataset": "ESC-50", "val_fold": 4, "test_fold": 5,
                                 "epochs": args.epochs, "hidden": list(hidden), "steps": args.steps}
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(store, separators=(",", ":"), default=float))

    print(json.dumps(store["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
