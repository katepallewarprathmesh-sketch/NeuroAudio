"""PANNs Cnn14 encoder in plain PyTorch (AudioSet-pretrained).

The published Cnn14 checkpoint (AudioSet, 527 classes, mAP 0.431) is the
strongest openly downloadable audio representation that fits a CPU budget. It
loads here with nothing but ``torch``: the module tree uses the checkpoint's own
parameter names (``conv_block1`` … ``conv_block6``, ``bn0``), and the mel basis
travels inside the checkpoint, so the front-end matches pretraining exactly.

Input layout follows the reference implementation: log-Mel frames in dB shaped
``(batch, mels, time)`` are treated as a single-row image, i.e. channels are the
mel bands and the frame axis is the image height.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Cnn14Encoder", "cnn14_encoder", "PANNS_URL", "mel_filterbank"]

PANNS_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
_CACHE = Path.home() / ".cache" / "neuroaudio" / "weights"


def mel_filterbank(sr: int = 32000, n_fft: int = 1024, n_mels: int = 64) -> torch.Tensor:
    """Triangular mel basis shaped ``(freq_bins, mels)`` like the checkpoint's ``melW``."""
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    mel_max = 2595.0 * torch.log10(torch.tensor(1.0 + (sr / 2) / 700.0, dtype=torch.float64))
    edges = torch.linspace(0.0, float(mel_max), n_mels + 2, dtype=torch.float64)
    hz = 700.0 * (10.0 ** (edges / 2595.0) - 1.0)
    fb = torch.zeros(n_mels, freqs.numel(), dtype=torch.float64)
    for i in range(n_mels):
        left, centre, right = float(hz[i]), float(hz[i + 1]), float(hz[i + 2])
        up = (freqs - left) / max(centre - left, 1e-9)
        down = (right - freqs) / max(right - centre, 1e-9)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb.transpose(0, 1).float()


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with batch norm and average pooling (PANNs block)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor, pool: tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool)


class Cnn14Encoder(nn.Module):
    """Cnn14 trunk (6 conv blocks, 64→512 channels) with a task classifier."""

    # PANNs Cnn14: the dB mel image is a single-channel input, the mel axis is
    # the image width and the frame axis is the height (pooled 6x -> T/64)
    CHANS = ((1, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048))

    def __init__(self, num_classes: int = 50, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)  # normalises the mel axis
        self.conv_block1 = ConvBlock(*self.CHANS[0])
        self.conv_block2 = ConvBlock(*self.CHANS[1])
        self.conv_block3 = ConvBlock(*self.CHANS[2])
        self.conv_block4 = ConvBlock(*self.CHANS[3])
        self.conv_block5 = ConvBlock(*self.CHANS[4])
        self.conv_block6 = ConvBlock(*self.CHANS[5])
        # attention heads carry pretrained weights for every block (unused in the
        # forward path but needed for a faithful state_dict load)
        self.fc1 = nn.Linear(2048, 2048)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(2048, num_classes)
        self.register_buffer("melW", mel_filterbank())
        self.loaded_keys: list[str] = []
        self.skipped_keys: list[str] = []
        if pretrained:
            self.load_pretrained()

    # -- weights -----------------------------------------------------------
    @staticmethod
    def download(force: bool = False) -> Path:
        _CACHE.mkdir(parents=True, exist_ok=True)
        path = _CACHE / "Cnn14.pth"
        if force or not path.exists() or path.stat().st_size < 300_000_000:
            urllib.request.urlretrieve(PANNS_URL, path)  # noqa: S310 - fixed URL
        return path

    def load_pretrained(self) -> None:
        blob = torch.load(self.download(), map_location="cpu", weights_only=False)
        state = blob.get("model", blob)
        own = self.state_dict()
        loaded, skipped = [], []
        for key, value in state.items():
            if key.startswith(("spectrogram_extractor", "logmel_extractor", "fc_audioset")):
                continue  # front-end rebuilt locally, classifier is new
            if key in own and own[key].shape == value.shape:
                own[key] = value
                loaded.append(key)
            else:
                skipped.append(key)
        self.load_state_dict(own)
        self.loaded_keys, self.skipped_keys = loaded, skipped

    # -- front-end ---------------------------------------------------------
    def logmel(self, wav: torch.Tensor) -> torch.Tensor:
        """``(B, samples)`` @32 kHz -> log-Mel dB ``(B, 64, frames)`` (frames = T/320)."""
        spec = torch.stft(
            wav,
            n_fft=1024,
            hop_length=320,
            win_length=1024,
            window=torch.hann_window(1024, device=wav.device),
            center=True,
            return_complex=True,
        ).abs()
        mel = spec.transpose(1, 2) @ self.melW  # (B, frames, 64)
        return (10.0 * torch.log10(torch.clamp(mel, min=1e-10))).transpose(1, 2)

    # -- trunk -------------------------------------------------------------
    def feature_grid(self, logmel: torch.Tensor) -> torch.Tensor:
        """``(B, 64, T)`` dB log-Mel -> ``(B, 2048, T/64, 1)`` feature map."""
        # (B, 64, T) -> (B, 64, T, 1): mel axis is the channel axis for bn0
        x = self.bn0(logmel.unsqueeze(3))
        # rearrange to PANNs' image layout: 1 input channel, height = frames, width = mels
        x = x.squeeze(3).transpose(1, 2).unsqueeze(1)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.conv_block5(x)
        x = self.conv_block6(x)
        return x

    def features(self, logmel: torch.Tensor) -> torch.Tensor:
        """Pooled ``(B, 2048)`` embedding (mean over time, as in PANNs' clip path)."""
        return self.feature_grid(logmel).mean(dim=(2, 3))

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.dropout(self.features(logmel)))


def cnn14_encoder(num_classes: int = 50, pretrained: bool = True, dropout: float = 0.2) -> Cnn14Encoder:
    return Cnn14Encoder(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
