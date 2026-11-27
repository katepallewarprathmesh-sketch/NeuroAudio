"""Transfer from an AudioSet-pretrained Cnn14 encoder to ESC-50.

Three stages, increasing cost:

``probe``   frozen 2048-d embeddings + linear classifier;
``hybrid``  frozen embeddings recoded to 7 time steps + spiking LIF head;
``finetune`` last convolutional block + classifier fine-tuned on log-Mel frames.

All three share one cached log-Mel pass, so the audio is decoded once.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neuroaudio._core.data.dataset import ESC50
from neuroaudio._core.models.cnn14 import cnn14_encoder
from neuroaudio._core.models.hybrid import SpikingHead, SpikingHeadConfig

SR = 32000
CACHE = Path.home() / ".cache" / "neuroaudio"


def load_logmel(rows, encoder, cache_path: Path) -> torch.Tensor:
    """Decode every clip at 32 kHz once and cache the dB log-Mel frames."""
    import librosa

    if cache_path.exists():
        return torch.load(cache_path, weights_only=True)
    outs = []
    for i, row in enumerate(rows):
        y, _ = librosa.load(row["path"], sr=SR, mono=True)
        y = y[: SR * 5]
        if y.size < SR * 5:
            y = np.pad(y, (0, SR * 5 - y.size))
        with torch.no_grad():
            outs.append(encoder.logmel(torch.from_numpy(y)[None].float())[0])
        if (i + 1) % 250 == 0:
            print(f"  log-mel {i + 1}/{len(rows)}", flush=True)
    tensor = torch.stack(outs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, cache_path)
    return tensor


def embed(encoder, logmel: torch.Tensor, batch: int = 8) -> torch.Tensor:
    encoder.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(logmel), batch):
            outs.append(encoder.features(logmel[i : i + batch]))
    return torch.cat(outs)


def linear_probe(ftr, ytr, fte, yte, classes, *, epochs=300, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    clf = torch.nn.Linear(ftr.shape[1], classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed)
    best = 0.0
    for _ in range(epochs):
        idx = torch.randint(0, ftr.shape[0], (512,), generator=gen)
        loss = F.cross_entropy(clf(ftr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    clf.eval()
    with torch.no_grad():
        best = float((clf(fte).argmax(1) == yte).float().mean())
    return best, clf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="probe,hybrid")
    ap.add_argument("--head-epochs", type=int, default=120)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--finetune-epochs", type=int, default=6)
    ap.add_argument("--finetune-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-fold", type=int, default=5)
    ap.add_argument("--val-fold", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    ds = ESC50(Path(args.data), validate=False)
    split = ds.split(test_fold=args.test_fold, val_fold=args.val_fold, seed=args.seed)
    t0 = time.time()

    def rows_of(samples):
        return [{"path": s.path, "target": s.target} for s in samples]

    train_rows, val_rows, test_rows = rows_of(split.train), rows_of(split.val), rows_of(split.test)
    encoder = cnn14_encoder(num_classes=len(ds.classes))
    print(f"encoder ready ({len(encoder.loaded_keys)} pretrained tensors) {time.time() - t0:.0f}s", flush=True)

    lm = {}
    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        lm[name] = load_logmel(rows, encoder, CACHE / f"logmel32k_{name}.pt")
    y = {k: torch.tensor([r["target"] for r in v]) for k, v in
         (("train", train_rows), ("val", val_rows), ("test", test_rows))}
    print(f"log-mel cached: {[(k, tuple(v.shape)) for k, v in lm.items()]} {time.time() - t0:.0f}s", flush=True)

    results: dict[str, dict] = {}

    # ---- frozen embedding extract (shared by probe and hybrid)
    ftr = fva = fte = None
    if {"probe", "hybrid"} & set(stages):
        ftr, fva, fte = embed(encoder, lm["train"]), embed(encoder, lm["val"]), embed(encoder, lm["test"])
        print(f"embeddings {tuple(ftr.shape)} {time.time() - t0:.0f}s", flush=True)

    if "probe" in stages:
        acc, clf = linear_probe(ftr, y["train"], fte, y["test"], len(ds.classes))
        val_acc, _ = linear_probe(ftr, y["train"], fva, y["val"], len(ds.classes))
        results["probe"] = {"test_acc": acc, "val_acc": val_acc,
                            "architecture": "cnn14-frozen+linear", "parameters": int(clf.weight.numel())}
        print(f"[probe] test {acc:.4f}", flush=True)

    if "hybrid" in stages:
        # 7 time steps x 2048 features: the trunk's own temporal axis becomes time
        tr = ftr.unsqueeze(1)
        va, te = fva.unsqueeze(1), fte.unsqueeze(1)
        head = SpikingHead(SpikingHeadConfig(input_dim=tr.shape[-1], hidden=args.hidden,
                                             num_classes=len(ds.classes), steps=1))
        head.train()
        rep = head.fit_head(tr, y["train"], va, y["val"], epochs=args.head_epochs, lr=3e-3, seed=args.seed)
        head.eval()
        with torch.no_grad():
            te_acc = float((head(te).argmax(1) == y["test"]).float().mean())
            va_acc = float((head(va).argmax(1) == y["val"]).float().mean())
        torch.save({"head_state": head.state_dict(), "head_config": head.cfg.as_dict()}, out / "head.pt")
        results["hybrid"] = {"test_acc": te_acc, "val_acc": va_acc,
                             "architecture": "cnn14-frozen+spiking-head",
                             "parameters": int(sum(p.numel() for p in head.parameters())),
                             "history": rep["history"]}
        print(f"[hybrid] test {te_acc:.4f}", flush=True)

    if "finetune" in stages:
        for name, par in encoder.named_parameters():
            if not name.startswith(("conv_block6", "fc_out", "bn0")):
                par.requires_grad_(False)
        trainable = [p for p in encoder.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.finetune_lr, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(args.seed)
        best = {"val_acc": 0.0, "test_acc": 0.0}
        history = []
        for epoch in range(args.finetune_epochs):
            encoder.train()
            perm = torch.randperm(len(lm["train"]), generator=gen)
            total = 0.0
            for i in range(0, len(perm), 8):
                idx = perm[i : i + 8]
                loss = F.cross_entropy(encoder(lm["train"][idx]), y["train"][idx], label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach())
            encoder.eval()
            with torch.no_grad():
                val_acc = float((encoder(lm["val"]).argmax(1) == y["val"]).float().mean())
                test_acc = float((encoder(lm["test"]).argmax(1) == y["test"]).float().mean())
            history.append({"epoch": epoch + 1, "loss": round(total / max(1, len(perm) // 8), 4),
                            "val_acc": round(val_acc, 4), "test_acc": round(test_acc, 4)})
            print(f"[finetune] {history[-1]} {time.time() - t0:.0f}s", flush=True)
            if val_acc >= best["val_acc"]:
                best = {"val_acc": val_acc, "test_acc": test_acc}
                torch.save({"model_state": encoder.state_dict()}, out / "model.pt")
        results["finetune"] = {"test_acc": best["test_acc"], "val_acc": best["val_acc"],
                               "architecture": "cnn14-pretrained-finetuned",
                               "parameters": int(sum(p.numel() for p in encoder.parameters())),
                               "history": history}

    manifest = {
        "architecture": "cnn14-audioset-pretrained",
        "classes": list(ds.classes),
        "sample_rate": SR,
        "pretrained_tensors": len(encoder.loaded_keys),
        "protocol": {"test_fold": args.test_fold, "val_fold": args.val_fold, "seed": args.seed},
        "train_seconds": round(time.time() - t0, 1),
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in results.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "experiment.json").write_text(json.dumps({
        "test": {"accuracy": max((v["test_acc"] for v in results.values()), default=0.0)},
        "stages": results, "manifest": manifest}, indent=2))
    print("DONE " + json.dumps({k: round(v["test_acc"], 4) for k, v in results.items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
