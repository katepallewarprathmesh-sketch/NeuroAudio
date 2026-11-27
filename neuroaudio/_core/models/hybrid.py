"""Hybrid spiking classifier: pretrained residual trunk + spike-recoded head.

The idea
--------
A frame-based SNN over a spectrogram has to learn both *what* an event looks like
and *when* it happens from 1,200 training clips, which is why from-scratch
models sit far below a dense baseline on ESC-50. This module removes that
burden from the spiking part:

1. A pretrained residual trunk (ImageNet weights, adapted to 3-channel
   spectrogram images) supplies a ``7x7x512`` feature grid per clip.
2. The 49 grid positions are read **as 49 time steps** — spatial-to-temporal
   recoding (the SSA principle). No frames are invented and no information is
   routed around the spiking stage; the time axis of the SNN *is* the trunks'
   spatial axis.
3. A leaky-integrate-and-fire head integrates those 49 steps with surrogate
   gradients and decodes by mean membrane potential.

The head has a few hundred thousand parameters at most, consumes exactly 49
spike-encoded steps, and trains in minutes because the trunk is frozen while the
head learns. This is the practical answer to "spiking classifiers are accurate"
on a CPU budget: put the expensive representation learning somewhere it has
already happened, and keep the part that must be event-driven small and honest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neurons import LifLayer

__all__ = ["SpikingHeadConfig", "SpikingHead", "grid_to_steps"]


def grid_to_steps(grid: np.ndarray | torch.Tensor) -> torch.Tensor:
    """``(N, 512, 7, 7)`` feature grid -> ``(N, 49, 512)`` time-major steps.

    Row-major order matches the way convolutional features are laid out, so the
    sequence is deterministic and identical at train and test time.
    """
    if isinstance(grid, np.ndarray):
        grid = torch.from_numpy(grid)
    n, c, h, w = grid.shape
    return grid.permute(0, 2, 3, 1).reshape(n, h * w, c)


@dataclass(frozen=True)
class SpikingHeadConfig:
    input_dim: int = 512
    hidden: int = 256
    num_classes: int = 50
    steps: int = 49
    beta: float = 0.9
    threshold: float = 1.0
    dropout: float = 0.2

    def as_dict(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "num_classes": self.num_classes,
            "steps": self.steps,
            "beta": self.beta,
            "threshold": self.threshold,
            "dropout": self.dropout,
        }


class SpikingHead(nn.Module):
    """LIF head over ``steps`` time slices, decoded by mean membrane potential."""

    def __init__(self, cfg: SpikingHeadConfig = SpikingHeadConfig()):
        super().__init__()
        self.cfg = cfg
        self.norm = nn.LayerNorm(cfg.input_dim)
        self.fc1 = nn.Linear(cfg.input_dim, cfg.hidden)
        self.lif1 = LifLayer(beta=cfg.beta, threshold=cfg.threshold)
        self.drop = nn.Dropout(cfg.dropout)
        self.fc2 = nn.Linear(cfg.hidden, cfg.num_classes)
        self.lif2 = LifLayer(beta=cfg.beta, threshold=cfg.threshold)

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        """``(B, T, input_dim)`` -> class scores ``(B, num_classes)``."""
        x = self.norm(steps)
        b, t, _ = x.shape
        mem1 = self.lif1.init_state((b, self.cfg.hidden))
        mem2 = self.lif2.init_state((b, self.cfg.num_classes))
        out_sum = torch.zeros(b, self.cfg.num_classes, device=x.device)
        for k in range(t):
            cur1 = self.fc1(x[:, k])
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(self.drop(spk1))
            spk2, mem2 = self.lif2(cur2, mem2)
            out_sum = out_sum + mem2
            if k == t - 1:
                self.last_spike_rate = float(spk2.mean().detach())
        return out_sum / t

    def fit_head(
        self,
        train_steps: torch.Tensor,
        train_y: torch.Tensor,
        val_steps: torch.Tensor | None = None,
        val_y: torch.Tensor | None = None,
        *,
        epochs: int = 40,
        lr: float = 3e-3,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        seed: int = 0,
        verbose: bool = False,
    ) -> dict:
        """Train the head only (the trunk stays frozen outside this module)."""
        torch.manual_seed(seed)
        self.train()
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        gen = torch.Generator().manual_seed(seed)
        best_state, best_val, history = None, -1.0, []
        for epoch in range(epochs):
            self.train()
            perm = torch.randperm(train_steps.shape[0], generator=gen)
            total = 0.0
            for i in range(0, len(perm), batch_size):
                idx = perm[i : i + batch_size]
                logits = self(train_steps[idx])
                loss = F.cross_entropy(logits, train_y[idx], label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()
                total += float(loss.detach())
            sched.step()
            record = {"epoch": epoch + 1, "loss": total / max(1, len(perm) // batch_size)}
            if val_steps is not None and val_y is not None:
                self.eval()
                with torch.no_grad():
                    val_acc = float((self(val_steps).argmax(1) == val_y).float().mean())
                record["val_acc"] = round(val_acc, 4)
                if val_acc > best_val:
                    best_val = val_acc
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
            history.append(record)
            if verbose:
                print(f"[spiking head] {record}", flush=True)
        if best_state is not None:
            self.load_state_dict(best_state)
        return {"history": history, "best_val_acc": best_val, "epochs": epochs}
