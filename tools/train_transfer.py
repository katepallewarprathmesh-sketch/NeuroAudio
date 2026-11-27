"""Transfer learning from pretrained audio/vision encoders to ESC-50.

Stages (each written to its own run directory):

``cnn14-probe``    AudioSet-pretrained Cnn14, frozen embeddings (2048-d) + linear head
``cnn14-spiking``  same embeddings -> LIF spiking head (surrogate gradients)
``resnet-ft``      ImageNet ResNet-18 on 3-channel spectrogram images, fine-tuned

The point of the frozen path is that it is *strong*: a pretrained audio trunk
already separates ESC-50 classes, so the spiking head only has to learn a
decision boundary. That is where an event-driven classifier becomes accurate
without training millions of parameters from 1 200 clips.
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

CACHE = Path.home() / ".cache" / "neuroaudio"
SR = 32000


def logmel_split(split, encoder, split_name: str) -> torch.Tensor:
    """32 kHz mono, 5 s, Cnn14 log-Mel in dB; cached per split."""
    cache = CACHE / f"logmel32k_{split_name}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=True)
    import librosa

    outs = []
    for i, sample in enumerate(split):
        y, _ = librosa.load(sample.path, sr=SR, mono=True)
        y = y[: SR * 5]
        if y.size < SR * 5:
            y = np.pad(y, (0, SR * 5 - y.size))
        with torch.no_grad():
            outs.append(encoder.logmel(torch.from_numpy(y)[None].float())[0])
        if (i + 1) % 250 == 0:
            print(f"  log-mel {split_name} {i + 1}/{len(split)}", flush=True)
    tensor = torch.stack(outs)
    torch.save(tensor, cache)
    return tensor


def embed(encoder, logmel: torch.Tensor, batch: int = 8) -> torch.Tensor:
    encoder.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(logmel), batch):
            outs.append(encoder.features(logmel[i : i + batch]))
    return torch.cat(outs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--stage", default="cnn14-probe,cnn14-spiking")
    ap.add_argument("--head-epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--probe-epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-fold", type=int, default=5)
    ap.add_argument("--val-fold", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    stages = [s.strip() for s in args.stage.split(",") if s.strip()]
    ds = ESC50(Path(args.data), validate=False)
    split = ds.split(test_fold=args.test_fold, val_fold=args.val_fold, seed=args.seed)
    y = {k: torch.tensor([s.target for s in getattr(split, k)]) for k in ("train", "val", "test")}
    out_root = Path(args.out)
    t0 = time.time()

    encoder = cnn14_encoder(num_classes=len(ds.classes))
    print(f"encoder: {len(encoder.loaded_keys)} AudioSet-pretrained tensors", flush=True)
    lm = {k: logmel_split(getattr(split, k), encoder, k) for k in ("train", "val", "test")}
    emb = {k: embed(encoder, v) for k, v in lm.items()}
    print(f"embeddings {tuple(emb['train'].shape)} in {time.time() - t0:.0f}s", flush=True)

    results = {}
    if "cnn14-probe" in stages:
        torch.manual_seed(args.seed)
        clf = torch.nn.Linear(emb["train"].shape[1], len(ds.classes))
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        gen = torch.Generator().manual_seed(args.seed)
        for _ in range(args.probe_epochs):
            idx = torch.randint(0, len(emb["train"]), (512,), generator=gen)
            loss = F.cross_entropy(clf(emb["train"][idx]), y["train"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            test_acc = float((clf(emb["test"]).argmax(1) == y["test"]).float().mean())
            val_acc = float((clf(emb["val"]).argmax(1) == y["val"]).float().mean())
        results["cnn14-probe"] = {"test_acc": test_acc, "val_acc": val_acc,
                                 "parameters": int(clf.weight.numel()),
                                 "architecture": "cnn14-audioset-frozen+linear"}
        out = out_root / "cnn14_probe"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"classifier": clf.state_dict()}, out / "head.pt")
        print(f"[cnn14-probe] test {test_acc:.4f}", flush=True)

    if "cnn14-spiking" in stages:
        head = SpikingHead(SpikingHeadConfig(input_dim=emb["train"].shape[1], hidden=args.hidden,
                                             num_classes=len(ds.classes), steps=1))
        rep = head.fit_head(emb["train"].unsqueeze(1), y["train"], emb["val"].unsqueeze(1), y["val"],
                            epochs=args.head_epochs, lr=3e-3, seed=args.seed)
        head.eval()
        with torch.no_grad():
            test_acc = float((head(emb["test"].unsqueeze(1)).argmax(1) == y["test"]).float().mean())
            val_acc = float((head(emb["val"].unsqueeze(1)).argmax(1) == y["val"]).float().mean())
        results["cnn14-spiking"] = {"test_acc": test_acc, "val_acc": val_acc,
                                   "parameters": int(sum(p.numel() for p in head.parameters())),
                                   "architecture": "cnn14-audioset-frozen+LIF-spiking-head",
                                   "history": rep["history"]}
        out = out_root / "cnn14_spiking"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"head_state": head.state_dict(), "head_config": head.cfg.as_dict()}, out / "head.pt")
        print(f"[cnn14-spiking] test {test_acc:.4f} params {results['cnn14-spiking']['parameters']:,}", flush=True)

    for name, res in results.items():
        out = out_root / name.replace("cnn14-", "cnn14_")
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({
            "architecture": res["architecture"],
            "classes": list(ds.classes),
            "sample_rate": SR,
            "pretrained": "Cnn14 AudioSet (mAP 0.431), frozen",
            "protocol": {"test_fold": args.test_fold, "val_fold": args.val_fold, "seed": args.seed},
            "parameters": res["parameters"],
            "test": {"accuracy": res["test_acc"]},
            "val": {"accuracy": res["val_acc"]},
            "train_seconds": round(time.time() - t0, 1),
        }, indent=2))
        (out / "history.json").write_text(json.dumps(res.get("history", []), indent=2))
    print("DONE " + json.dumps({k: round(v["test_acc"], 4) for k, v in results.items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
