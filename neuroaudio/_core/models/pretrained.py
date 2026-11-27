"""Pretrained residual encoders, implemented in plain PyTorch.

Why not use a vision library: the wheel here is CUDA-linked and cannot import,
and a deployment project should not depend on one anyway. The ResNet-18
definition below is the standard one and loads the official ImageNet weights
byte-for-byte, which makes pretrained features available with nothing but
``torch``.

The encoder is used two ways:

* **frozen features** — ``features()`` returns the pooled 512-d map per clip,
  used for linear probes and as input to the spiking readout;
* **spatial-to-temporal recoding** — ``feature_grid()`` returns the ``7x7``
  feature map, whose 49 positions double as 49 time steps for a spiking
  classifier (see :mod:`neuroaudio._core.models.hybrid`).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ResNetEncoder", "resnet18_encoder", "WEIGHTS_URL"]

WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
_CACHE = Path.home() / ".cache" / "neuroaudio" / "weights"


class _BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        residual = x if self.downsample is None else self.downsample(x)
        return F.relu(out + residual)


class ResNetEncoder(nn.Module):
    """ResNet-18 trunk (ImageNet weights) adapted to 3-channel spectrograms."""

    def __init__(self, num_classes: int = 50, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.in_ch = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)
        if pretrained:
            self.load_pretrained()

    def _make_layer(self, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_BasicBlock(self.in_ch, out_ch, stride)]
        self.in_ch = out_ch
        layers += [_BasicBlock(out_ch, out_ch) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    # -- weights -----------------------------------------------------------
    @staticmethod
    def download(force: bool = False) -> Path:
        _CACHE.mkdir(parents=True, exist_ok=True)
        path = _CACHE / "resnet18.pth"
        if force or not path.exists():
            urllib.request.urlretrieve(WEIGHTS_URL, path)  # noqa: S310 - fixed URL
        return path

    def load_pretrained(self) -> None:
        state = torch.load(self.download(), map_location="cpu", weights_only=True)
        own = self.state_dict()
        # the classifier is re-initialised for audio classes
        state = {k: v for k, v in state.items() if k in own and k != "fc.weight" and k != "fc.bias"}
        own.update(state)
        self.load_state_dict(own)

    # -- forward -----------------------------------------------------------
    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)

    def feature_grid(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` spectrogram images -> ``(B, 512, 7, 7)`` feature grid."""
        return self.trunk(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` -> pooled ``(B, 512)`` embedding."""
        grid = self.feature_grid(x)
        return F.adaptive_avg_pool2d(grid, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.features(x)))


def resnet18_encoder(num_classes: int = 50, pretrained: bool = True, dropout: float = 0.2) -> ResNetEncoder:
    return ResNetEncoder(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
