"""Train the spiking convolutional front-end on fold 5.

    python tools/conv_train.py --epochs 30 --out runs/conv_snn.json

Same features, same encoder, same split as the shipped dense model, so the only
difference is the front-end. Writes a JSON artefact that records the fold, seed,
step latency and peak memory next to the accuracy, because a conv stack that
wins accuracy but blows the budget is not a win for an always-on device.

Checkpoints every epoch, so an interrupted run resumes instead of restarting.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


def _conv_module():
    """Load tools/conv_snn.py for its model and feature code (no duplication)."""
    spec = importlib.util.spec_from_file_location("conv_snn", ROOT / "tools" / "conv_snn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _peak_mb() -> float:
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def _forward_batch(model, split: np.ndarray, idx: torch.Tensor, tile: int = 2):
    """Run a batch in tiles so the float32 copy is never the whole batch.

    The raster for one clip is 100 x 512, so widening 32 of them at once to
    float32 is 6.5 MB and the autograd graph of the conv stack on top of that is
    what exceeded the memory budget. Two clips at a time keeps the same effective
    batch size for the optimiser step at a fraction of the peak.
    """
    if len(idx) <= tile:
        return model(torch.from_numpy(split[idx.numpy()]).float())
    parts = [model(torch.from_numpy(split[idx[i:i + tile].numpy()]).float())
             for i in range(0, len(idx), tile)]
    return torch.cat(parts)


@torch.no_grad()
def _accuracy(model, x: np.ndarray, y: torch.Tensor, batch: int = 8, steps: int | None = None):
    model.eval()
    preds = []
    for i in range(0, len(x), batch):
        preds.append(model(torch.from_numpy(x[i:i + batch]).float()).argmax(1))
    return float((torch.cat(preds) == y).float().mean())


def _latency(model, sample: torch.Tensor, repeats: int = 5) -> float:
    model.eval()
    with torch.no_grad():
        model(sample)                     # warm caches
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(sample)
        return round((time.perf_counter() - t0) / repeats * 1000, 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT.parent / ".cache" / "neuroaudio" / "esc50"))
    ap.add_argument("--out", default="runs/conv_snn.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--encoder", default="multichannel")
    ap.add_argument("--ckpt", default="/var/tmp/conv_snn_ckpt.pt")
    ap.add_argument("--reset", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args(argv)

    conv = _conv_module()
    cache = ROOT / "runs" / "cache" / "conv_snn_feats.npz"
    feats, labels = conv._features(Path(args.data), args.steps, args.encoder, cache)
    # keep the arrays the loader already produced: a second astype(uint8) copy of
    # all three splits was 18 MB of nothing on a 2 GB box
    data = {k: np.ascontiguousarray(v, dtype=np.uint8) for k, v in feats.items()}
    y = {k: torch.from_numpy(v) for k, v in labels.items()}
    print(f"spike rasters: train {data['train'].shape}, "
          f"input spikes/clip {float(data['train'].mean()):.2f}", flush=True)

    torch.manual_seed(args.seed)
    model = conv.ConvSpikingNet(steps=args.steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)

    ckpt = Path(args.ckpt)
    start, history, best = 1, [], {"val_acc": -1.0, "test_acc": 0.0, "epoch": 0}
    if ckpt.exists() and not args.reset:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, history, best = state["epoch"] + 1, state["history"], state["best"]
        for _ in range(state["epoch"]):
            sched.step()
        print(f"resuming at epoch {start} (best val {best['val_acc']})", flush=True)

    t0 = time.perf_counter()
    for epoch in range(start, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(data["train"]), generator=gen)
        run = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            loss = F.cross_entropy(_forward_batch(model, data["train"], idx),
                                   y["train"][idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss.detach()) * len(idx)
        sched.step()
        val = _accuracy(model, data["val"], y["val"])
        history.append({"epoch": epoch, "val_acc": round(val, 4),
                        "train_loss": round(run / len(perm), 4)})
        if val > best["val_acc"]:
            best = {"val_acc": round(val, 4), "epoch": epoch,
                    "test_acc": round(_accuracy(model, data["test"], y["test"]), 4)}
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch, "best": best, "history": history}, ckpt)
        print(f"  epoch {epoch:2d} val {val:.4f} best {best['val_acc']:.4f} "
              f"test@best {best['test_acc']:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)

    sample = torch.from_numpy(data["test"][:1]).float()
    result = {
        "model": "conv spiking front-end (spikes in, LIF conv, LIF conv, LIF readout)",
        "encoder": args.encoder,
        "steps": args.steps,
        "seed": args.seed,
        "fold": 5,
        "epochs": args.epochs,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best": best,
        "history": history,
        "latency_ms_per_clip": _latency(model, sample),
        "peak_rss_mb": _peak_mb(),
        "train_seconds": round(time.perf_counter() - t0),
        "spikes_per_clip": round(float(data["train"].mean()) * args.steps * 512, 2),
    }
    out = Path(args.out if Path(args.out).is_absolute() else ROOT / args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    store = json.loads(out.read_text()) if out.exists() else {"runs": []}
    key = (result["model"], result["seed"], result["steps"])
    store["runs"] = [r for r in store["runs"]
                     if (r.get("model"), r.get("seed"), r.get("steps")) != key]
    store["runs"].append(result)
    store["protocol"] = ("fold 5 test, fold 4 plus 15 % of the remaining folds for "
                         "validation, identical encoder and features to the dense model")
    out.write_text(json.dumps(store, indent=1) + "\n")
    print(f"\nwrote {out}\nbest val {best['val_acc']} test {best['test_acc']} "
          f"latency {result['latency_ms_per_clip']} ms/clip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
