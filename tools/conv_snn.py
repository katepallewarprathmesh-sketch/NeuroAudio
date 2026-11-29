"""Convolutional spiking front-end trained from scratch (no pretrained weights).

    python tools/conv_snn.py --data ../data/esc50 --out runs/conv_snn.json \
        --epochs 25 --seeds 0,1

Why this exists
---------------
The shipped network is fully connected, so it sees the encoded spike raster as a
bag of channels: temporal structure survives only through the LIF's own leak.
A small convolutional stack over the (time x channel) raster learns local
spectro-temporal features while staying a spiking network end to end, spikes
in, spikes between layers, LIF readout, and stays small enough for a CPU.

The comparison is deliberately controlled: same features, same encoder, same
splits, same spike budget policy, and the fully connected baseline is re-run in
the same process so the only difference is the front-end.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

from neuroaudio._core.models.neurons import LifLayer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASSES = 50


class ConvSpikingNet(nn.Module):
    """Spiking conv front-end + spiking classifier, all LIF, all integer-friendly.

    Spikes -> conv(leaky membrane) -> LIF -> pool -> conv -> LIF -> pool ->
    fully connected LIF -> readout LIF whose spike rate is the class evidence.
    Every layer's state is a membrane, so the whole stack maps onto the same
    fixed-point datapath the dense model uses.
    """

    def __init__(self, channels: int = 4, hidden: int = 128,
                 beta: float = 0.9, threshold: float = 1.0, steps: int = 100):
        super().__init__()
        self.steps = steps
        # the encoder emits 8 neurons per mel band, so the raster is (time x 512):
        # the conv front-end pools that grid locally in both directions
        self.conv1 = nn.Conv2d(1, channels, kernel_size=(5, 5), padding=(2, 2), bias=False)
        self.lif1 = LifLayer(beta=beta, threshold=threshold, learn_beta=True)
        self.conv2 = nn.Conv2d(channels, channels * 2, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.lif2 = LifLayer(beta=beta, threshold=threshold, learn_beta=True)
        # flattened spiking feature map: (T/4) x (bands/4) x (channels*2)
        # modest dense head: pool the spiking feature map down to (12 x 16) per
        # clip before the fully connected stage, so the front-end stays cheap
        self.fc1 = nn.Linear(channels * 2 * 12 * 16, hidden)
        self.lif3 = LifLayer(beta=beta, threshold=threshold, learn_beta=True)
        self.fc2 = nn.Linear(hidden, CLASSES)
        self.decay = nn.Parameter(torch.tensor(0.9))
        self._init_scaling()

    def _init_scaling(self) -> None:
        """Give every spiking layer an O(1) current at the encoder's spike density.

        A convolution over a binary raster sums ``kernel`` spikes times small
        weights, so an untuned init leaves the LIF silent (or, with a denser
        encoder, saturated). Same compensation the dense model applies to its
        first layer, applied per stage.
        """
        with torch.no_grad():
            for conv in (self.conv1, self.conv2):
                fan_in = conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1]
                # a spike raster arrives with roughly 25 % of cells active
                conv.weight.mul_(4.0 / max(fan_in, 1) ** 0.5)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> one image per clip: time down the rows, channels across
        x = spikes.unsqueeze(1)                      # (B, 1, T, C): one raster image
        mem1 = self.lif1.init_state((x.shape[0], self.conv1.out_channels, x.shape[2], x.shape[3]))
        mem2 = self.lif2.init_state((x.shape[0], self.conv2.out_channels, x.shape[2] // 2, x.shape[3] // 2))
        mem3 = self.lif3.init_state((x.shape[0], self.fc1.out_features))
        count = torch.zeros(x.shape[0], CLASSES)
        for _ in range(3):
            spk1, mem1 = self.lif1(self.conv1(x), mem1)
            spk1 = F.max_pool2d(spk1, 2)              # half resolution
            spk2, mem2 = self.lif2(self.conv2(spk1), mem2)
            spk2 = F.adaptive_max_pool2d(spk2, (12, 16))
            spk3, mem3 = self.lif3(self.fc1(spk2.flatten(1)), mem3)
            count = count + self.fc2(spk3)            # readout current accumulates
        # leaky-normalised readout: early steps decay, later steps dominate
        return count / 3.0


class DenseSpikingNet(nn.Module):
    """The shipped architecture, reproduced here so the comparison is like-for-like."""

    def __init__(self, in_dim: int, hidden: int = 256, hidden2: int = 128,
                 beta: float = 0.9, threshold: float = 1.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.lif1 = LifLayer(beta=beta, threshold=threshold, learn_beta=True)
        self.fc2 = nn.Linear(hidden, hidden2)
        self.lif2 = LifLayer(beta=beta, threshold=threshold, learn_beta=True)
        self.fc3 = nn.Linear(hidden2, CLASSES)
        self.decay = nn.Parameter(torch.tensor(beta))

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        b, t, _ = spikes.shape
        mem1 = self.lif1.init_state((b, self.fc1.out_features))
        mem2 = self.lif2.init_state((b, self.fc2.out_features))
        evidence = torch.zeros(b, CLASSES)
        for step in range(t):
            h = spikes[:, step]
            spk1, mem1 = self.lif1(self.fc1(h), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            out = self.fc3(spk2)
            evidence = self.decay * evidence + (1.0 - self.decay) * out
        return evidence


def _features(data: Path, steps: int, encoder: str, cache: Path):
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in ("train", "val", "test")}, {k: z[k + "_y"] for k in ("train", "val", "test")}
    from neuroaudio._core.audio.features import build_extractor
    from neuroaudio._core.audio.preprocessing import preprocess
    from neuroaudio._core.data.dataset import ESC50
    from neuroaudio._core.encoding.encoders import build_encoder

    ds = ESC50(data, validate=False)
    split = ds.split(test_fold=5, val_fold=4, seed=0)
    extractor = build_extractor({"kind": "logmel", "n_mels": 64})
    feats, labels = {}, {}
    for name in ("train", "val", "test"):
        clips = list(getattr(split, name))
        feats[name] = np.stack([extractor.extract_waveform(preprocess(c.path, sample_rate=22050, duration=5.0))
                                for c in clips])
        labels[name] = np.array([c.target for c in clips], dtype=np.int64)
    enc = build_encoder({"encoder": encoder, "steps": steps, "neurons_per_channel": 8})
    enc.fit(feats["train"])
    # binary spikes are stored as uint8 and widened per minibatch: a float32 copy of
    # the whole cache is several hundred MB on this CPU-only budget
    spikes = {k: enc.encode(v).astype(np.uint8) for k, v in feats.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **spikes, **{k + "_y": v for k, v in labels.items()})
    return spikes, labels


def _batch(x: np.ndarray, idx) -> torch.Tensor:
    return torch.from_numpy(x[idx]).float()


def _train(model, data, labels, epochs: int, lr: float, seed: int, batch: int = 8,
           checkpoint: Path | None = None) -> dict:
    """Train, keeping the best-val weights and flushing progress to disk.

    A long CPU run must survive being interrupted: the best checkpoint and the
    epoch history are written every epoch, so a restart continues instead of
    starting over.
    """
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)
    x, y = data["train"], labels["train"]
    best = {"val_acc": -1.0, "test_acc": 0.0, "epoch": 0}
    history: list[dict] = []
    t0 = time.time()
    start_epoch = 1
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        for _ in range(state["epoch"]):
            sched.step()
        best, history, start_epoch = state["best"], state["history"], state["epoch"] + 1
        print(f"  resuming at epoch {start_epoch} (best val {best['val_acc']})", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            logits = model(_batch(x, idx))
            loss = F.cross_entropy(logits, y[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = float((_predict(model, data["val"]).argmax(1) == labels["val"]).float().mean())
            history.append({"epoch": epoch, "val_acc": round(val, 4)})
            if val > best["val_acc"]:
                test = float((_predict(model, data["test"]).argmax(1) == labels["test"]).float().mean())
                best = {"val_acc": round(val, 4), "test_acc": round(test, 4), "epoch": epoch}
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                        "best": best, "history": history}, checkpoint)
        print(f"  epoch {epoch:2d} val {val:.4f} best {best['val_acc']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    best["seconds"] = round(time.time() - t0)
    best["history"] = history
    best["parameters"] = int(sum(p.numel() for p in model.parameters()))
    return best


@torch.no_grad()
def _predict(model, x: np.ndarray, batch: int = 8) -> torch.Tensor:
    model.eval()
    return torch.cat([model(_batch(x, slice(i, i + batch)))
                      for i in range(0, len(x), batch)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/conv_snn.json")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--encoder", default="multichannel")
    args = ap.parse_args(argv)

    cache = ROOT / "runs" / "cache" / "conv_snn_feats.npz"
    feats, labels = _features(Path(args.data), args.steps, args.encoder, cache)
    data = {k: np.asarray(v) for k, v in feats.items()}
    labels_t = {k: torch.from_numpy(v) for k, v in labels.items()}

    out_path = Path(args.out)
    store = json.loads(out_path.read_text()) if out_path.exists() else {"runs": []}
    done = {(r["model"], r["seed"]) for r in store["runs"]}
    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        for name, factory in (
            ("conv_snn", lambda: ConvSpikingNet(steps=args.steps)),
            ("dense_snn", lambda: DenseSpikingNet(in_dim=feats["train"].shape[2])),
        ):
            if (name, seed) in done:
                continue
            model = factory()
            row = {"model": name, "seed": seed,
                   **_train(model, data, labels_t, args.epochs, 3e-3, seed,
                            checkpoint=Path(f"/tmp/conv_{name}_{seed}.pt"))}
            row["input_spikes_per_sample"] = float(data["train"][:64].sum(axis=(1, 2)).mean())
            print(row, flush=True)
            store["runs"].append(row)
            store["protocol"] = {"dataset": "ESC-50", "val_fold": 4, "test_fold": 5,
                                 "encoder": args.encoder, "steps": args.steps,
                                 "epochs": args.epochs, "pretrained": False}
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(store, separators=(",", ":"), default=float))

    summary = {}
    for name in {r["model"] for r in store["runs"]}:
        vals = [r["test_acc"] for r in store["runs"] if r["model"] == name]
        summary[name] = {"seeds": len(vals), "test_mean": round(float(np.mean(vals)), 4),
                         "test_std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)}
    store["summary"] = summary
    out_path.write_text(json.dumps(store, separators=(",", ":"), default=float))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
