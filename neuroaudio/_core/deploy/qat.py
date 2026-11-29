"""Quantisation-aware training (QAT) for the spiking classifier.

Post-training quantisation loses accuracy because the network never saw integer
weights. QAT fixes that the standard way: during a short fine-tune the forward
pass uses *fake-quantised* weights (round to the integer grid, scale back), while
the backward pass keeps the straight-through gradient, so the weights adapt to
the grid they will be stored on.

The model is left with float storage at the end — the same convention as
:func:`neuroaudio._core.deploy.backends.quantize_module`, so a checkpoint stays
portable and any export path (PTQ or QAT) reads identical parameter shapes.

Typical use::

    from neuroaudio._core.deploy.qat import QATConfig, qat_finetune

    history = qat_finetune(model, train_spikes, train_labels, val_spikes, val_labels,
                           QATConfig(epochs=3, bits=8))
    qat_weights = model          # float storage, quantisation-aware
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["QATConfig", "FakeQuantLinear", "qat_finetune", "quantization_grid"]


@dataclass(frozen=True)
class QATConfig:
    """Fine-tune schedule and the integer grid to train against."""

    bits: int = 8
    epochs: int = 3
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-4
    patience: int = 2
    seed: int = 0
    per_channel: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "bits": self.bits,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "patience": self.patience,
            "seed": self.seed,
            "per_channel": self.per_channel,
        }


class FakeQuantLinear(nn.Linear):
    """``nn.Linear`` whose forward pass sees symmetric integer-valued weights.

    ``q = round(w / s).clamp(-qmax, qmax) * s`` with the straight-through
    estimator (``w + (q - w).detach()``), which is numerically the same grid a
    deployment toolchain applies, without changing the parameter layout.
    """

    def __init__(self, linear: nn.Linear, bits: int = 8, per_channel: bool = True,
                 enabled: bool = True) -> None:
        super().__init__(linear.in_features, linear.out_features,
                         bias=linear.bias is not None)
        self.load_state_dict(linear.state_dict())
        self.bits = int(bits)
        self.per_channel = per_channel
        self.enabled = bool(enabled)
        self.last_scale: torch.Tensor | None = None

    def quantized_weight(self) -> torch.Tensor:
        qmax = float(2 ** (self.bits - 1) - 1)
        w = self.weight
        if self.per_channel:
            scale = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1) / qmax
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            q = torch.round(w / scale[:, None]).clamp(-qmax, qmax) * scale[:, None]
            self.last_scale = scale.detach()
        else:
            s = w.detach().abs().max() / qmax
            s = s if float(s) > 0 else torch.ones((), dtype=w.dtype)
            q = torch.round(w / s).clamp(-qmax, qmax) * s
            self.last_scale = s.detach().reshape(1).expand(w.shape[0])
        return w + (q - w).detach()   # straight-through estimator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.quantized_weight() if self.enabled else self.weight
        return F.linear(x, w, self.bias)


def quantization_grid(model: nn.Module, bits: int = 8) -> dict[str, float]:
    """Per-layer weight scale implied by the trained weights (report only)."""
    qmax = float(2 ** (bits - 1) - 1)
    out: dict[str, float] = {}
    for name, param in model.named_parameters():
        if param.dim() < 2:
            continue
        flat = param.detach().reshape(param.shape[0], -1)
        scale = flat.abs().amax(dim=1) / qmax
        out[name] = float(scale.mean())
    return out


def _swap(model: nn.Module, bits: int, per_channel: bool) -> list[tuple[str, nn.Linear, nn.Linear]]:
    """Replace every Linear with a fake-quant version; return (path, fake, original)."""
    originals: list[tuple[str, nn.Linear, nn.Linear]] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, FakeQuantLinear):
                continue
            if isinstance(child, nn.Linear):
                fake = FakeQuantLinear(child, bits=bits, per_channel=per_channel)
                setattr(module, child_name, fake)
                originals.append((f"{name}.{child_name}" if name else child_name, fake, child))
    return originals


def _restore(model: nn.Module, originals: list[tuple[str, nn.Linear, nn.Linear]]) -> None:
    """Put the plain Linears back, carrying the fine-tuned weights with them."""
    for path, fake, original in originals:
        with torch.no_grad():
            original.weight.copy_(fake.weight)
            if original.bias is not None and fake.bias is not None:
                original.bias.copy_(fake.bias)
        parent_path, _, leaf = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, leaf, original)


EVAL_BATCH = 64


@torch.no_grad()
def _accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
              batch_size: int = EVAL_BATCH) -> float:
    """Accuracy without materialising the whole eval set at once.

    A spiking forward pass keeps a full timestep trace per sample, so evaluating
    a large split in a single batch is a memory bug, not a speed decision.
    """
    model.eval()
    correct = 0
    for i in range(0, len(x), batch_size):
        logits = _logits(model, x[i:i + batch_size])
        correct += int((logits.argmax(1) == y[i:i + batch_size]).sum())
    return correct / max(len(x), 1)


def _logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x, return_output=True) if hasattr(model, "return_output") else model(x)
    return out.logits if hasattr(out, "logits") else out


def qat_finetune(
    model,
    train_spikes: torch.Tensor,
    train_labels: torch.Tensor,
    val_spikes: torch.Tensor | None = None,
    val_labels: torch.Tensor | None = None,
    cfg: QATConfig | None = None,
) -> dict[str, Any]:
    """Short fine-tune against the integer weight grid.

    Returns a history with the accuracy before/after and the weights of the best
    epoch kept in place (float storage, quantisation-aware).
    """
    cfg = cfg or QATConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    before = _accuracy(model, train_spikes, train_labels)
    val_before = None if val_spikes is None else _accuracy(model, val_spikes, val_labels)

    # fake-quant layers adopt the float weights exactly, so accuracy is continuous
    originals = _swap(model, cfg.bits, cfg.per_channel)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    best = {"epoch": 0, "val_acc": -1.0, "state": copy.deepcopy(model.state_dict())}
    history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "val_acc": []}
    bad = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_spikes), generator=gen)
        total = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            logits = _logits(model, train_spikes[idx])
            loss = F.cross_entropy(logits, train_labels[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        train_acc = _accuracy(model, train_spikes, train_labels)
        val_acc = _accuracy(model, val_spikes, val_labels) if val_spikes is not None else train_acc
        history["train_loss"].append(total / max(len(train_spikes), 1))
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if val_acc > best["val_acc"] + 1e-9:
            best = {"epoch": epoch, "val_acc": val_acc, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
        if cfg.patience and bad >= cfg.patience:
            break

    model.load_state_dict(best["state"])
    after = _accuracy(model, train_spikes, train_labels)
    val_after = None if val_spikes is None else _accuracy(model, val_spikes, val_labels)
    _restore(model, originals)   # keep plain Linears in the checkpoint
    return {
        "config": cfg.as_dict(),
        "train_acc_before": before,
        "train_acc_after": after,
        "val_acc_before": val_before,
        "val_acc_after": val_after,
        "best_epoch": best["epoch"],
        "history": history,
        "grid_mean_scale": quantization_grid(model, cfg.bits),
        "note": "float storage kept; weights trained against the integer grid",
    }
