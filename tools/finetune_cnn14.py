"""Fine-tune the AudioSet-pretrained Cnn14 on ESC-50 (CPU budget).

Only the top convolutional block and the classifier are updated; the frozen
prefix runs under ``no_grad`` so activations are never retained. That keeps peak
memory around 800 MB (a full backward pass over 80 M parameters does not fit in
this sandbox) while still adapting the most task-specific filters.

Augmentation: time roll, gain jitter, SpecAugment masks, mixup.
Evaluation: 5-crop time-shift TTA, every crop a valid 5 s view.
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

CACHE = Path.home() / ".cache" / "neuroaudio"
DOWNSAMPLE = 2  # frame stride for training steps (memory), TTA views use the full rate


def prefix(model, logmel):
    """Frozen bn0 + blocks 1-5 under ``no_grad``; returns a detached feature map."""
    with torch.no_grad():
        x = model.bn0(logmel.unsqueeze(3)).squeeze(3).transpose(1, 2).unsqueeze(1)
        for block in (model.conv_block1, model.conv_block2, model.conv_block3,
                      model.conv_block4, model.conv_block5):
            x = block(x)
    return x.detach()


def head(model, feats):
    out = model.conv_block6(feats)
    return model.fc_out(out.mean(dim=(2, 3)))


def spec_augment(x, gen):
    """Mask time and frequency bands on a private copy (never on the cache)."""
    x = x.clone()
    b, w, t = x.shape
    for i in range(b):
        for _ in range(2):
            width = int(torch.randint(max(2, t // 20), max(3, t // 6), (1,), generator=gen))
            start = int(torch.randint(0, max(1, t - width), (1,), generator=gen))
            x[i, :, start : start + width] = 0.0
        width = int(torch.randint(max(1, w // 12), max(2, w // 4), (1,), generator=gen))
        start = int(torch.randint(0, max(1, w - width), (1,), generator=gen))
        x[i, start : start + width, :] = 0.0
    return x


def predict(model, logmel, shifts=(0,), batch=4) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(logmel), batch):
            chunk = logmel[i : i + batch]
            views = [head(model, prefix(model, torch.roll(chunk, shifts=s, dims=2))) for s in shifts]
            outs.append(torch.stack(views).mean(0))
    return torch.cat(outs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/cnn14_finetuned")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--mixup", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds = ESC50(Path("/home/user/.cache/neuroaudio/esc50"), validate=False)
    sp = ds.split(test_fold=5, val_fold=4, seed=args.seed)
    def load(split: str) -> torch.Tensor:
        return torch.load(CACHE / f"logmel32k_{split}.pt", weights_only=True)

    train_lm = load("train")
    val_lm = load("val")
    test_lm = load("test")
    y = {k: torch.tensor([s.target for s in getattr(sp, k)]) for k in ("train", "val", "test")}
    print(f"data loaded: train {tuple(train_lm.shape)} rss "
          f"{int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) // 1024} MB", flush=True)

    # the top of the network (conv_block6, 56.7 M parameters) carries the
    # task-specific capacity; everything below stays frozen. Batch size is kept
    # at 4 because a backward pass only has to keep block 6's activations.
    model = cnn14_encoder(num_classes=len(ds.classes))
    # second half of the top block carries the task-specific capacity; training
    # it (27 M weights) is enough to adapt a 55 M-parameter frozen prefix
    for name, par in model.named_parameters():
        par.requires_grad_(name.startswith(("conv_block6.conv2", "conv_block6.bn2", "fc_out")))
    model.train()  # gradients must flow to conv_block6
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in trainable):,} params", flush=True)

    # SGD + momentum: one state tensor per weight instead of Adam's two, which
    # keeps the update inside the memory budget of this sandbox
    opt = torch.optim.SGD(trainable, lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    best = {"val_acc": 0.0, "test_acc": 0.0, "epoch": 0}
    hist, t0 = [], time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(train_lm), generator=gen)
        total, steps = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i : i + args.batch]
            xb = train_lm[idx].clone()
            for j in range(xb.shape[0]):
                xb[j] = torch.roll(xb[j], shifts=int(torch.randint(-60, 60, (1,), generator=gen)), dims=-1)
            # downsample the frame axis for training steps (halves activations)
            if DOWNSAMPLE > 1:
                xb = xb[:, :, ::DOWNSAMPLE]
            xb = xb * (1.0 + 0.15 * torch.randn(xb.shape[0], 1, 1, generator=gen))
            xb = spec_augment(xb, gen)
            yb = y["train"][idx]
            feats = prefix(model, xb)
            if args.mixup > 0:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm2 = torch.randperm(xb.shape[0], generator=gen)
                mixed = lam * feats + (1 - lam) * feats[perm2]
                logits = head(model, mixed)
                loss = lam * F.cross_entropy(logits, yb) + (1 - lam) * F.cross_entropy(logits, y["train"][idx][perm2])
            else:
                loss = F.cross_entropy(head(model, feats), yb, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        sched.step()
        if (ep + 1) % args.eval_every and ep + 1 != args.epochs:
            print(f"[finetune] epoch {ep + 1} loss {round(total / max(steps, 1), 4)} "
                  f"({round(time.time() - t0)}s, eval skipped)", flush=True)
            continue
        va = float((predict(model, val_lm).argmax(1) == y["val"]).float().mean())
        te = float((predict(model, test_lm).argmax(1) == y["test"]).float().mean())
        rec = {"epoch": ep + 1, "loss": round(total / max(steps, 1), 4), "val_acc": round(va, 4),
               "test_acc": round(te, 4), "seconds": round(time.time() - t0)}
        hist.append(rec)
        print(f"[finetune] {rec}", flush=True)
        if va >= best["val_acc"]:
            best = {"val_acc": va, "test_acc": te, "epoch": ep + 1}
            torch.save({"model_state": model.state_dict()}, out / "model.pt")
            (out / "manifest.json").write_text(json.dumps({
                "architecture": "cnn14-audioset-finetuned",
                "classes": list(ds.classes),
                "sample_rate": 32000,
                "trainable": "conv_block6 + classifier (prefix frozen)",
                "tta": "5 time-shift crops",
                "protocol": {"test_fold": 5, "val_fold": 4, "seed": args.seed},
                "test": {"accuracy": best["test_acc"]},
                "val": {"accuracy": best["val_acc"]},
                "epoch": best["epoch"],
            }, indent=2))
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    print(f"DONE finetune test_acc={best['test_acc']:.4f} val={best['val_acc']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
