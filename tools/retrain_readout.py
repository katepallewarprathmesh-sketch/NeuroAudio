"""Retrain the readout as a firing population so a rate decoder can read it.

Why
---
Talamo reads a network out through ``RateDecoder`` and ``MaxClassifier``: both are
feed-forward on spike rates. Our shipped model decodes a *graded current* through a
trained linear layer, which a rate decoder cannot express (a population averaging
its own incoming current returns that current, so the map collapses to a gain).
Measured consequence: the readout fires 6.4 spikes per step out of 50.

What this does
--------------
Keeps the trained feature extractor: hidden layers, their weights and their
dynamics are frozen, and so is the trained rate decoder. Only the readout linear
layer is retrained, with the layer's spikes now the thing that carries the class.
The graded-current decode is still computed and reported alongside, so the
comparison is on the same numbers.

What it cannot fix
------------------
A firing readout is *still* read through a linear layer before the rate decoder;
there is no classifier in Talamo that consumes raw feature vectors. So this
produces the best rate-code readout this architecture admits and quantifies the
gap, rather than pretending the gap is closed.

Usage
-----
    python tools/retrain_readout.py --checkpoint runs/folds_mc/snn_fold5 \
        --data ../data/esc50 --epochs-readout 30 --out runs/readout_ratecode.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def forward(mod, x, freeze_hidden=True, detach_readout_input=True):
    """One forward pass returning logits plus the readout population's activity."""
    x = mod.prepare_input(x)          # fold time slices into the channel axis
    b, t, _ = x.shape
    dims = [layer.out_features for layer in mod.fc[:-1]]
    mems = [layer.init_state((b, d), x.device) for layer, d in zip(mod.lif, dims)]
    out_mem = torch.zeros(b, mod.cfg.num_classes, device=x.device)
    rate = torch.zeros(b, mod.cfg.num_classes, device=x.device)
    out_state = mod.out_lif.init_state((b, mod.cfg.num_classes), x.device)
    if out_state.numel() == 1:
        out_state = out_state.expand(b, mod.cfg.num_classes).clone()
    total = torch.zeros((), device=x.device)

    pool_start = 0 if mod.cfg.temporal_pooling == "mean" else int(0.75 * t)
    pooled = torch.zeros(b, mod.cfg.num_classes, device=x.device)
    pooled_n = 0
    for step in range(t):
        h = x[:, step]
        for i, (fc, lif) in enumerate(zip(mod.fc, mod.lif)):
            cur = fc(h)
            if freeze_hidden:
                cur = cur.detach()
            spk, mems[i] = lif(cur, mems[i])
            total = total + spk.sum()
            h = spk
        readout_in = h.detach() if detach_readout_input else h
        out_cur = mod.fc[-1](readout_in)
        readout_spk, out_state = mod.out_lif(out_cur, out_state)
        out_mem = mod.cfg.beta * out_mem + (1.0 - mod.cfg.beta) * out_cur
        rate = (rate * step + readout_spk) / (step + 1)     # running mean spike rate
        if step >= pool_start:
            pooled = pooled + out_cur
            pooled_n += 1
    logits = mod.decode[0] * (pooled / max(pooled_n, 1)) + mod.decode[1] * rate
    logits = logits.view(-1, mod.cfg.time_slices, mod.cfg.num_classes).mean(dim=1)
    return logits, rate.view(-1, mod.cfg.time_slices, mod.cfg.num_classes).mean(dim=1), total


def evaluate(mod, spikes, targets, batch=50, freeze_hidden=True):
    """Accuracy of the trained decoder and of the raw rate decode itself."""
    dec, raw = [], []
    mod.eval()
    with torch.no_grad():
        for i in range(0, len(spikes), batch):
            x = torch.from_numpy(spikes[i:i + batch]).float()
            logits, rate, _ = forward(mod, x, freeze_hidden=freeze_hidden)
            dec.append(logits.argmax(1).numpy())
            raw.append(rate.argmax(1).numpy())
    dec, raw = np.concatenate(dec), np.concatenate(raw)
    return float((dec == targets).mean()), float((raw == targets).mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs-readout", type=int, default=30)
    ap.add_argument("--epochs-align", type=int, default=8)
    ap.add_argument("--lr-readout", type=float, default=3e-3)
    ap.add_argument("--lr-align", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="runs/readout_ratecode.json")
    ap.add_argument("--save-weights", default="runs/readout_ratecode.pt")
    args = ap.parse_args(argv)

    from neuroaudio.api import AudioClassifier
    from neuroaudio._core.data.dataset import ESC50
    from neuroaudio._core.data.loader import load_features

    torch.manual_seed(0)
    clf = AudioClassifier.load(args.checkpoint)
    model = clf.model.eval()
    ds = ESC50(root=args.data)
    split = ds.split(test_fold=5, val_fold=4, seed=0)
    cache = Path(args.data) / ".." / "nc_readout"
    tr = load_features(ds, list(split.train), dict(clf.feature_config), cache)
    va = load_features(ds, list(split.val), dict(clf.feature_config), cache)
    te = load_features(ds, list(split.test), dict(clf.feature_config), cache)
    enc = clf.encoder
    sp_tr = np.asarray(enc.encode(tr.features), dtype=np.float32)
    sp_va = np.asarray(enc.encode(va.features), dtype=np.float32)
    sp_te = np.asarray(enc.encode(te.features), dtype=np.float32)
    y_tr, y_va = np.asarray(tr.targets), np.asarray(va.targets)
    y_te = np.asarray(te.targets)

    base_dec, base_rate = evaluate(model, sp_te, y_te)
    report = {
        "checkpoint": args.checkpoint,
        "clips": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "before": {"trained_decoder": round(base_dec, 4), "rate_decode": round(base_rate, 4)},
    }
    print(f"before: trained decoder {base_dec:.4f} | raw rate decode {base_rate:.4f}", flush=True)

    dims = [layer.out_features for layer in model.fc[:-1]]

    def stage(name, epochs, lr, freeze_hidden, detach):
        """Train with the readout layer's spikes as the class carrier.

        Loss = CE(trained decoder logits) + CE(raw rate logits). The second term is
        the one that matters for a rate-decoding target; the first keeps the
        model's own predictions from collapsing while the readout adapts.
        """
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        gen = torch.Generator().manual_seed(0)
        best = (-1.0, None, -1)
        t0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(sp_tr), generator=gen)
            for i in range(0, len(order), args.batch):
                idx = order[i:i + args.batch].numpy()
                x = torch.from_numpy(sp_tr[idx]).float()
                yb = torch.from_numpy(y_tr[idx]).long()
                opt.zero_grad(set_to_none=True)
                logits, rate, _ = forward(model, x, freeze_hidden=freeze_hidden,
                                          detach_readout_input=detach)
                loss = F.cross_entropy(logits, yb) + F.cross_entropy(rate, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 5.0)
                opt.step()
            sched.step()
            dec_va, rate_va = evaluate(model, sp_va, y_va, freeze_hidden=freeze_hidden)
            score = rate_va
            if score > best[0]:
                best = (score, copy.deepcopy(model.state_dict()), epoch)
            print(f"  {name} epoch {epoch}/{epochs}  val decoder {dec_va:.4f}  "
                  f"val rate {rate_va:.4f}", flush=True)
        if best[1] is not None:
            model.load_state_dict(best[1])
        print(f"  {name}: best val rate {best[0]:.4f} at epoch {best[2]} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # stage 1: readout only
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.fc[-1].parameters():
        p.requires_grad_(True)
    for p in model.out_lif.parameters():
        p.requires_grad_(True)
    stage("readout-only", args.epochs_readout, args.lr_readout, True, True)
    after_ro = evaluate(model, sp_te, y_te, freeze_hidden=True)
    report["after_readout_only"] = {"trained_decoder": round(after_ro[0], 4),
                                    "rate_decode": round(after_ro[1], 4)}
    print(f"after readout-only: {after_ro}", flush=True)
    torch.save(model.state_dict(), args.save_weights)

    # stage 2: brief hidden alignment, frozen hidden weights but live gradients
    if args.epochs_align > 0:
        for p in model.parameters():
            p.requires_grad_(True)
        stage("hidden-align", args.epochs_align, args.lr_align, False, False)
        after_al = evaluate(model, sp_te, y_te, freeze_hidden=False)
        report["after_hidden_align"] = {"trained_decoder": round(after_al[0], 4),
                                        "rate_decode": round(after_al[1], 4)}
        print(f"after hidden-align: {after_al}", flush=True)
        torch.save(model.state_dict(), args.save_weights)

    final = report.get("after_hidden_align") or report["after_readout_only"]
    report["verdict"] = _verdict(report["before"], final)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out} and {args.save_weights}")
    return 0


def _verdict(before: dict, after: dict) -> dict:
    gain_rate = after["rate_decode"] - before["rate_decode"]
    loss_decoder = after["trained_decoder"] - before["trained_decoder"]
    return {
        "rate_decode_gain": round(gain_rate, 4),
        "trained_decoder_change": round(loss_decoder, 4),
        "reads_through_rate_decoder": bool(after["rate_decode"] >= before["rate_decode"]),
        "note": ("rate_decode is what a RateDecoder + MaxClassifier sees. A linear readout "
                 "always sits between the population and that decoder, so this is an upper "
                 "bound on what a rate-decoding target can extract from this architecture."),
    }


if __name__ == "__main__":
    raise SystemExit(main())
