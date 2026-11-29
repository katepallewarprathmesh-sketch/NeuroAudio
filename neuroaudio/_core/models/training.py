"""Training loops for the ANN and SNN pipelines (spec §4.5, §4.6, §7).

Both loops share the same schedule, optimiser choice, early stopping on the
validation split, and checkpoint format. Training is deterministic for a fixed
seed as far as the framework allows (``torch.use_deterministic_algorithms`` is
opt-in because some LIF kernels have no deterministic GPU path).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..models.snn import SNNModel
from ..models.sparsity import SparsityConfig, spike_penalty

__all__ = ["TrainConfig", "fit_ann", "fit_snn", "history_to_jsonable"]


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adam" | "adamw" | "sgd"
    scheduler: str = "cosine"  # "cosine" | "none"
    patience: int = 8  # early stopping on validation accuracy
    seed: int = 0
    device: str = "cpu"
    num_workers: int = 0
    label_smoothing: float = 0.0
    grad_clip: float | None = 1.0
    deterministic: bool = False
    log_every: int = 1
    sparsity: SparsityConfig = field(default_factory=SparsityConfig)
    # on-the-fly spike-train augmentation: independently re-drop spikes at this
    # rate, so the encoder's receptive field never sees the same raster twice.
    # A binary raster has no other low-variance axis to augment on the device.
    spike_dropout: float = 0.0

    def as_dict(self) -> dict:
        out = asdict(self)
        out["sparsity"] = asdict(self.sparsity)
        return out


def _set_seed(seed: int, deterministic: bool = False) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def _make_scheduler(opt: torch.optim.Optimizer, cfg: TrainConfig):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    return None


def _iter_batches(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, generator=None
):
    n = x.shape[0]
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield x[idx], y[idx]


def _drop_spikes(x: torch.Tensor, rate: float, generator=None) -> torch.Tensor:
    """Independently zero each input spike at ``rate`` with probability.

    Applied per minibatch to the already-encoded raster, so it costs one
    comparison and no re-encoding, and the model never sees the identical
    spike train in two epochs.
    """
    keep = torch.rand(x.shape, generator=generator, device=x.device) >= rate
    return x * keep.to(x.dtype)


@torch.no_grad()
def _evaluate(model, x: torch.Tensor, y: torch.Tensor, batch_size: int) -> tuple[float, float]:
    model.eval()
    total_loss, correct = 0.0, 0
    for xb, yb in _iter_batches(x, y, batch_size, shuffle=False):
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum"))
        correct += int((logits.argmax(1) == yb).sum())
    n = max(x.shape[0], 1)
    return total_loss / n, correct / n


def _train(
    model: torch.nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    cfg: TrainConfig,
    on_epoch=None,
) -> tuple[dict[str, list[float]], dict]:
    _set_seed(cfg.seed, cfg.deterministic)
    device = torch.device(cfg.device)
    model.to(device)
    train_x, train_y = train_x.to(device), train_y.to(device)
    val_x, val_y = val_x.to(device), val_y.to(device)

    opt = _make_optimizer(model, cfg)
    sched = _make_scheduler(opt, cfg)
    gen = torch.Generator().manual_seed(cfg.seed)

    history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    # spike-activity shaping only applies to models that expose SNNOutput
    shaped = bool(cfg.sparsity.penalty > 0) and hasattr(model, "return_output")
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": -1, "state": None}
    best_state = None
    bad_epochs = 0
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for xb, yb in _iter_batches(train_x, train_y, cfg.batch_size, True, gen):
            if cfg.spike_dropout > 0:
                xb = _drop_spikes(xb, cfg.spike_dropout, gen)
            opt.zero_grad(set_to_none=True)
            if shaped:
                out = model(xb, return_output=True)
                logits = out.logits
                loss = F.cross_entropy(logits, yb, label_smoothing=cfg.label_smoothing)
                loss = loss + spike_penalty(out, cfg.sparsity)
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=cfg.label_smoothing)
            loss.backward()
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                )
            opt.step()
            run_loss += float(loss.detach()) * xb.shape[0]
            run_correct += int((logits.detach().argmax(1) == yb).sum())
            run_n += xb.shape[0]
        if sched is not None:
            sched.step()

        train_loss, train_acc = run_loss / max(run_n, 1), run_correct / max(run_n, 1)
        if val_x.shape[0]:
            val_loss, val_acc = _evaluate(model, val_x, val_y, cfg.batch_size)
        else:
            val_loss, val_acc = float("nan"), float("nan")
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        score = val_acc if not np.isnan(val_acc) else train_acc
        if score > best["val_acc"] + 1e-9:
            best.update(val_acc=score, val_loss=val_loss, epoch=epoch)
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if on_epoch:
            on_epoch(epoch, history)
        if cfg.patience and bad_epochs >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "best_epoch": best["epoch"],
        "best_val_acc": best["val_acc"],
        "best_val_loss": best["val_loss"],
        "epochs_run": len(history["train_loss"]),
        "train_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
        "config": cfg.as_dict(),
    }
    return history, info


def fit_ann(
    model,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    cfg: TrainConfig,
    on_epoch=None,
):
    """Train an ANN on flat feature vectors or image tensors."""
    return _train(model, train_x, train_y, val_x, val_y, cfg, on_epoch)


def fit_snn(
    model: SNNModel,
    train_spikes: torch.Tensor,
    train_y: torch.Tensor,
    val_spikes: torch.Tensor,
    val_y: torch.Tensor,
    cfg: TrainConfig,
    on_epoch=None,
):
    """Train an SNN with BPTT through surrogate gradients on binary spikes."""
    return _train(model, train_spikes, train_y, val_spikes, val_y, cfg, on_epoch)


def history_to_jsonable(history: dict[str, list[float]]) -> str:
    return json.dumps(history, indent=2)
