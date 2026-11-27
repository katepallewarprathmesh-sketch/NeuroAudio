"""Conventional (dense / CNN) ANN baselines for audio classification (spec §4.5).

Two architectures are provided:

``mlp`` (primary baseline)
    Feature vector -> Linear -> ReLU -> Dropout -> Linear -> ReLU -> Linear(50).
    Matches the SNN's parameter budget so the ANN/SNN comparison is meaningful.

``cnn`` (secondary baseline)
    2-D log-Mel input -> [Conv2d-BN-ReLU-MaxPool] x3 -> global pool -> Linear(50).

Both are plain ``torch.nn.Module``s with a uniform ``forward`` contract, so the
training and inference code is shared.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

__all__ = ["ANNConfig", "ANNModel", "count_parameters"]


@dataclass(frozen=True)
class ANNConfig:
    kind: str = "mlp"  # "mlp" | "cnn"
    input_dim: int = 13824  # 64 mels x 216 frames (log-Mel, 5 s @ 22.05 kHz)
    num_classes: int = 50
    hidden: tuple[int, ...] = (256, 128)
    dropout: float = 0.3
    # CNN options (input_shape = (1, n_mels, frames) or (2, C, F, T))
    input_shape: tuple[int, ...] = (1, 64, 216)
    base_channels: int = 16

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "hidden": list(self.hidden),
            "dropout": self.dropout,
            "input_shape": list(self.input_shape),
            "base_channels": self.base_channels,
        }


class MLP(nn.Module):
    def __init__(self, cfg: ANNConfig):
        super().__init__()
        dims = [cfg.input_dim, *cfg.hidden]
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(inplace=True), nn.Dropout(cfg.dropout)]
        layers += [nn.Linear(dims[-1], cfg.num_classes)]
        self.net = nn.Sequential(*layers)
        self.cfg = cfg  # stored so checkpoints can rebuild the exact topology
        self.n_layers = len(dims)  # informative: number of linear layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(1)
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, cfg: ANNConfig):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        c = cfg.base_channels
        self.features = nn.Sequential(
            block(cfg.input_shape[0], c),
            block(c, c * 2),
            block(c * 2, c * 4),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(c * 4, cfg.num_classes)
        )
        self.cfg = cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def ANNModel(cfg: ANNConfig) -> nn.Module:
    if cfg.kind == "mlp":
        return MLP(cfg)
    if cfg.kind == "cnn":
        return CNN(cfg)
    raise ValueError(f"Unknown ANN kind {cfg.kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
