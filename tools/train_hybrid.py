"""Train the high-accuracy paths on ESC-50 spectrogram images.

Two backends, one feature cache:

``resnet``
    full fine-tuning of the pretrained residual trunk (best accuracy).
``hybrid``
    frozen trunk + spiking LIF head over 49 recoded time steps (event-driven
    head, hybrid accuracy).

Both write a ``model.pt`` + ``manifest.json`` pair next to the metrics JSON, so
``AudioClassifier``-style loading works the same way for every run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neuroaudio._core.audio.features import build_extractor
from neuroaudio._core.audio.preprocessing import preprocess
from neuroaudio._core.audio.spectrogram import SpectrogramImage, augment, to_images
from neuroaudio._core.data.dataset import ESC50
from neuroaudio._core.models.hybrid import SpikingHead, SpikingHeadConfig, grid_to_steps
from neuroaudio._core.models.pretrained import resnet18_encoder


def _features(samples, extractor) -> np.ndarray:
    return np.stack([extractor.extract_waveform(preprocess(s.path)) for s in samples])


def _predict(model, X, y, img, batch=32) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            imgs = to_images(X[i : i + batch], img)
            correct += int((model(imgs).argmax(1) == y[i : i + batch]).sum())
    return correct / len(X)


def _grids(model, X, img, batch=16) -> torch.Tensor:
    """Frozen trunk -> ``(N, 49, 512)`` time-major steps."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(grid_to_steps(model.feature_grid(to_images(X[i : i + batch], img))))
    return torch.cat(out)


def train_resnet(Xtr, ytr, Xva, yva, Xte, yte, img, classes, args) -> dict:
    torch.manual_seed(args.seed)
    model = resnet18_encoder(num_classes=len(classes))
    for name, par in model.named_parameters():  # early trunk stays frozen
        if name.startswith(("conv1", "bn1", "layer1", "layer2")):
            par.requires_grad_(False)
    trunk = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    opt = torch.optim.SGD(
        [{"params": model.fc.parameters(), "lr": args.lr * 20}, {"params": trunk, "lr": args.lr}],
        momentum=0.9,
        weight_decay=5e-5,
        nesterov=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    best = {"test_acc": 0.0, "val_acc": 0.0, "epoch": 0}
    history = []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb = augment(to_images(Xtr[idx.numpy()], img), gen)
            loss = F.cross_entropy(model(xb), ytr[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        sched.step()
        val_acc = _predict(model, Xva, yva, img)
        test_acc = _predict(model, Xte, yte, img)
        record = {
            "epoch": epoch + 1,
            "loss": round(total / max(1, len(perm) // args.batch_size), 4),
            "val_acc": round(val_acc, 4),
            "test_acc": round(test_acc, 4),
        }
        history.append(record)
        print(f"[resnet] {record}", flush=True)
        if val_acc >= best["val_acc"]:
            best = {"test_acc": test_acc, "val_acc": val_acc, "epoch": epoch + 1}
            torch.save({"model_state": model.state_dict()}, args.out / "model.pt")
    return {"history": history, "best": best, "architecture": "resnet18-pretrained",
            "parameters": int(sum(p.numel() for p in model.parameters()))}


def train_hybrid(Xtr, ytr, Xva, yva, Xte, yte, img, classes, args) -> dict:
    torch.manual_seed(args.seed)
    trunk = resnet18_encoder(num_classes=len(classes))
    for par in trunk.parameters():
        par.requires_grad_(False)
    tr_steps, va_steps, te_steps = (
        _grids(trunk, Xtr, img),
        _grids(trunk, Xva, img),
        _grids(trunk, Xte, img),
    )
    head = SpikingHead(
        SpikingHeadConfig(
            input_dim=tr_steps.shape[-1],
            hidden=args.hidden,
            num_classes=len(classes),
            steps=tr_steps.shape[1],
        )
    )
    result = head.fit_head(
        tr_steps,
        ytr,
        va_steps,
        yva,
        epochs=args.head_epochs,
        lr=args.head_lr,
        batch_size=64,
        seed=args.seed,
        verbose=False,
    )
    head.eval()
    with torch.no_grad():
        te_acc = float((head(te_steps).argmax(1) == yte).float().mean())
        va_acc = float((head(va_steps).argmax(1) == yva).float().mean())
    torch.save(
        {
            "trunk_state": trunk.state_dict(),
            "head_state": head.state_dict(),
            "head_config": head.cfg.as_dict(),
            "image_config": img.__dict__,
        },
        args.out / "model.pt",
    )
    return {
        "history": result["history"],
        "best": {"test_acc": te_acc, "val_acc": va_acc, "epoch": result["epochs"]},
        "architecture": "pretrained-trunk+spiking-head",
        "parameters": int(sum(p.numel() for p in head.parameters())),
        "trunk_parameters_frozen": int(sum(p.numel() for p in trunk.parameters())),
        "time_steps": int(tr_steps.shape[1]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["resnet", "hybrid"], default="resnet")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--head-epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head-lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-fold", type=int, default=5)
    ap.add_argument("--val-fold", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    np.random.seed(args.seed)

    ds = ESC50(Path(args.data), validate=False)
    split = ds.split(test_fold=args.test_fold, val_fold=args.val_fold, seed=args.seed)
    img = SpectrogramImage(size=args.size)
    extractor = build_extractor(img.as_extractor_config())

    t0 = time.time()
    X = {
        "train": _features(split.train, extractor),
        "val": _features(split.val, extractor),
        "test": _features(split.test, extractor),
    }
    y = {k: torch.tensor([s.target for s in getattr(split, k)]) for k in X}
    print(f"features ready in {time.time() - t0:.0f}s: {[(k, v.shape) for k, v in X.items()]}", flush=True)

    args.out = out  # normalise for the runners
    runner = train_resnet if args.backend == "resnet" else train_hybrid
    result = runner(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"], img, ds.classes, args)

    manifest = {
        "architecture": result["architecture"],
        "backend": args.backend,
        "classes": list(ds.classes),
        "feature_config": img.as_extractor_config(),
        "image_config": img.__dict__,
        "parameters": result.get("parameters"),
        "protocol": {"test_fold": args.test_fold, "val_fold": args.val_fold, "seed": args.seed},
        "train_seconds": round(time.time() - t0, 1),
        **{k: v for k, v in result.items() if k != "history"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "history.json").write_text(json.dumps(result["history"], indent=2))
    (out / "experiment.json").write_text(json.dumps({"test": {"accuracy": result["best"]["test_acc"]},
                                                     "val": {"accuracy": result["best"]["val_acc"]},
                                                     "manifest": manifest}, indent=2))
    print(f"DONE {args.backend} test_acc={result['best']['test_acc']:.4f} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
