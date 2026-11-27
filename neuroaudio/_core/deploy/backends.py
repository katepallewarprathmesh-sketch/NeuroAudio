"""Deployment backends for the spiking model.

The spiking network is the only stage in the pipeline that runs on a
neuromorphic device; feature extraction, spike encoding and decoding stay on the
host. This module keeps that boundary in one place:

* :class:`NeuroDevice` — the small contract a device plugin implements. A plugin
  registers itself under a name, so a new backend is one file and one import, not
  a change to the model, the pipeline or the CLI.
* :class:`HostDevice` — always available; executes the PyTorch module on the
  host. It is the exact reference execution.
* :func:`register_device` / :func:`get_device` / :func:`list_devices` — plugin
  registry.
* :class:`DeployedPipeline` — runs inference through a device and checks it
  against the host reference, reporting parity instead of assuming it.
* :func:`export_snn_deployment` — writes the device-ready artefact set: network
  topology, per-layer weight scales, and the host-side encode/decode hooks.

Design rules that make the plug-in boundary honest:

1. A backend must accept float32 spike trains of shape ``(B, T, F)`` and return
   float32 class scores ``(B, C)`` — exactly the tensors the host module sees.
2. Weight quantisation is applied on the host for dense backends, and described
   in the export for integer backends, so a deployed model is *byte-identical*
   to the one used for the parity check.
3. Every deployment reports its own latency; nothing here invents energy numbers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import torch

__all__ = [
    "NeuroDevice",
    "HostDevice",
    "PluginDevice",
    "DeployedPipeline",
    "DeploymentReport",
    "register_device",
    "get_device",
    "list_devices",
    "host_only_fallback",
    "quantize_module",
    "export_snn_deployment",
]

_DEFAULT: "NeuroDevice | None" = None


@runtime_checkable
class NeuroDevice(Protocol):
    """Minimal contract a hardware backend implements.

    ``name``           short identifier used on the CLI and in reports.
    ``available``      whether the device can execute right now.
    ``run_spikes``     ``(B, T, F)`` float32 spikes -> ``(B, C)`` class scores.
    ``describe``       JSON-serialisable metadata (part number, cores, clocks…).
    """

    name: str

    @property
    def available(self) -> bool: ...

    def run_spikes(self, spikes: torch.Tensor) -> torch.Tensor: ...

    def describe(self) -> dict[str, Any]: ...


@dataclass
class HostDevice:
    """Host execution of the PyTorch spiking module (reference implementation)."""

    module: torch.nn.Module
    name: str = "host"

    @property
    def available(self) -> bool:
        return True

    def run_spikes(self, spikes: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.module(spikes)

    def describe(self) -> dict[str, Any]:
        params = sum(p.numel() for p in self.module.parameters())
        return {
            "device": "host",
            "backend": "pytorch",
            "threads": int(torch.get_num_threads()),
            "parameters": int(params),
        }


@dataclass
class PluginDevice:
    """Wrapper that adapts a registered plugin callable to the device contract."""

    name: str
    factory: Callable[[torch.nn.Module], Any]

    def build(self, module: torch.nn.Module) -> Any:
        return self.factory(module)


_REGISTRY: dict[str, Callable[[torch.nn.Module], Any]] = {}


def register_device(name: str, factory: Callable[[torch.nn.Module], Any]) -> None:
    """Register a device plugin.

    ``factory(module)`` returns an object with ``run_spikes``, ``available`` and
    ``describe``. Registering is enough for ``--device NAME`` to work everywhere.
    """
    if not name:
        raise ValueError("device name must be non-empty")
    _REGISTRY[name] = factory


def list_devices() -> list[str]:
    """All known devices, host first, then plugins in registration order."""
    return ["host", *sorted(_REGISTRY)]


def get_device(name: str, module: torch.nn.Module) -> NeuroDevice:
    """Instantiate a device by name (``host`` needs no plugin)."""
    if name in ("host", "cpu", ""):
        _install_host_default(module)
        return HostDevice(module)
    if name not in _REGISTRY:
        raise ValueError(
            f"unknown device {name!r}; known devices: {', '.join(list_devices())}. "
            "Register a backend with neuroaudio.register_device()."
        )
    device = _REGISTRY[name](module)
    if not getattr(device, "available", False):
        raise RuntimeError(
            f"device {name!r} is registered but not available (no hardware or driver found). "
            "Use device='host' to run the same model on the host."
        )
    if not hasattr(device, "name"):
        device.name = name
    return device


def host_only_fallback(module: torch.nn.Module) -> HostDevice:
    """Explicitly run on the host — never a silent substitution."""
    _install_host_default(module)
    return HostDevice(module)


def _install_host_default(module: torch.nn.Module) -> None:
    global _DEFAULT
    _DEFAULT = HostDevice(module)


def quantize_module(
    module: torch.nn.Module,
    bits: int = 8,
    mode: str = "per_layer",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Symmetric integer quantisation of the weight matrices (deployment prep).

    Returns the quantised module (float storage, integer-valued weights) and a
    description with the per-layer scale so the same integers can be replayed on
    a device. Activations stay in float, which keeps the host and device paths
    numerically comparable.
    """
    if bits < 2 or bits > 16:
        raise ValueError("bits must be between 2 and 16")
    qmax = float(2 ** (bits - 1) - 1)
    clone = type(module)(module.cfg) if hasattr(module, "cfg") else module
    if clone is not module:
        clone.load_state_dict(module.state_dict())
    scales: dict[str, float] = {}
    with torch.no_grad():
        for name, param in clone.named_parameters():
            if param.dim() < 2:
                continue  # biases and time constants stay in float
            if mode == "per_tensor":
                scale = float(param.abs().max().item()) / qmax or 1.0
                param.copy_(torch.round(param / scale).clamp(-qmax - 1, qmax) * scale)
                scales[name] = scale
            else:
                flat = param.reshape(param.shape[0], -1)
                scale = flat.abs().amax(dim=1) / qmax
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))
                q = torch.round(flat / scale[:, None]).clamp(-qmax - 1, qmax)
                param.copy_((q * scale[:, None]).reshape(param.shape))
                scales[name] = [float(s) for s in scale.tolist()]  # type: ignore[assignment]
    info = {
        "bits": bits,
        "mode": mode,
        "qmax": int(qmax),
        "weight_scales": scales,
        "activations": "float32",
        "note": "integer-valued weights with symmetric scales; dense backends replay the same integers",
    }
    return clone, info


@dataclass
class DeploymentReport:
    """Outcome of running one batch through a device, checked against the host."""

    device: str
    samples: int
    parity_accuracy: float
    max_abs_diff: float
    mean_abs_diff: float
    latency_ms: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "samples": self.samples,
            "top1_agreement": round(self.parity_accuracy, 6),
            "max_abs_diff": round(self.max_abs_diff, 6),
            "mean_abs_diff": round(self.mean_abs_diff, 6),
            "tolerance": 1e-4,
            "consistent": self.max_abs_diff <= 1e-4,
            "latency_ms": {k: round(v, 4) for k, v in self.latency_ms.items()},
            "metadata": self.metadata,
        }


class DeployedPipeline:
    """Run the spiking stage on a device and prove it matches the host model.

    ``DeployedPipeline(pipe, "host")`` is the reference; a plugin device is
    wrapped with the same code path, so accuracy between the two is directly
    comparable and any divergence shows up in ``parity`` rather than in a claim.
    """

    def __init__(self, pipeline, device: str = "host", *, tolerance: float = 1e-4):
        if getattr(pipeline, "architecture", None) != "snn":
            raise ValueError("only spiking pipelines can be deployed to a device")
        self.pipeline = pipeline
        self.tolerance = float(tolerance)
        self.device = get_device(device, pipeline.model)
        self.reference = HostDevice(pipeline.model)

    # -- inference ---------------------------------------------------------
    def _spikes(self, feats: np.ndarray) -> torch.Tensor:
        pipe = self.pipeline
        feats = pipe._front_end(np.asarray(feats, dtype=np.float32))
        feats = pipe._normalise(feats)
        assert pipe.encoder is not None
        spikes = pipe.encoder.encode(feats)
        # encoder returns (batch, steps, features) — exactly the device contract
        return torch.from_numpy(np.ascontiguousarray(spikes.astype(np.float32)))

    def predict_arrays(self, feats: np.ndarray) -> np.ndarray:
        """Class probabilities from raw feature maps ``(N, C, T)``."""
        spikes = self._spikes(feats)
        logits = self.device.run_spikes(spikes)
        return torch.softmax(logits, dim=1).numpy()

    def predict_file(self, audio_path) -> tuple[str, float]:
        """Whole-file decision on the device: label and confidence."""
        feats = self.pipeline.extractor.extract_file(audio_path)
        probs = self.predict_arrays(feats[None])[0]
        return str(self.pipeline.classes[int(np.argmax(probs))]), float(probs.max())

    def predict_signal(self, signal: np.ndarray, sample_rate: int) -> str:
        """Convenience: raw waveform -> predicted label on the device."""
        feats = self.pipeline.extractor.extract_waveform(
            np.asarray(signal, dtype=np.float32).reshape(-1)
        )
        probs = self.predict_arrays(feats[None])[0]
        return str(self.pipeline.classes[int(np.argmax(probs))])

    # -- verification ------------------------------------------------------
    def verify(self, feats: np.ndarray, *, warmup: int = 2) -> DeploymentReport:
        """Compare device output with the host reference on the same spikes."""
        sp = self._spikes(feats)
        for _ in range(warmup):
            self.device.run_spikes(sp[:1])
            self.reference.run_spikes(sp[:1])
        n = max(sp.shape[0], 1)
        t0 = time.perf_counter()
        dev_logits = self.device.run_spikes(sp)
        dev_ms = (time.perf_counter() - t0) * 1000.0 / n
        t1 = time.perf_counter()
        host_logits = self.reference.run_spikes(sp)
        host_ms = (time.perf_counter() - t1) * 1000.0 / n
        dev_p = torch.softmax(dev_logits, 1).numpy()
        host_p = torch.softmax(host_logits, 1).numpy()
        diff = np.abs(dev_p - host_p)
        return DeploymentReport(
            device=self.device.name,
            samples=int(sp.shape[0]),
            parity_accuracy=float((dev_p.argmax(1) == host_p.argmax(1)).mean()),
            max_abs_diff=float(diff.max()),
            mean_abs_diff=float(diff.mean()),
            latency_ms={"device_mean": float(dev_ms), "host_mean": float(host_ms)},
            metadata=self.device.describe(),
        )


def export_snn_deployment(
    pipeline,
    out_dir: str | Path,
    *,
    bits: int = 8,
    device: str = "host",
    classes: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Write the device-ready artefact set for the spiking stage.

    Files: ``topology.json`` (layer shapes, neuron parameters, time steps),
    ``quantization.json`` (per-layer integer scales), ``encoder.json``
    (host-side spike encoder state) and ``deployment.json`` (everything a
    device toolchain needs, plus the host parity reference). No weights are
    embedded — they are regenerated from the checkpoint.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = pipeline.model
    cfg = model.cfg.as_dict() if hasattr(model, "cfg") else {}
    labels = list(classes or pipeline.classes)

    quantised, qinfo = quantize_module(model, bits=bits)
    # probe width = the encoder's encoded width (input_dim * time_slices)
    probe_width = int(cfg.get("input_dim", 1)) * int(cfg.get("time_slices", 1))
    ref = HostDevice(model).run_spikes(torch.zeros(1, 4, probe_width))

    topology = {
        "architecture": "snn",
        "input_dim": int(cfg.get("input_dim", 0)),
        "hidden": list(cfg.get("hidden", ())),
        "num_classes": len(labels),
        "time_steps": int(cfg.get("steps", 0)) or None,
        "time_slices": int(cfg.get("time_slices", 1)),
        "neuron": {
            "model": "leaky-integrate-and-fire",
            "beta": cfg.get("beta"),
            "threshold": cfg.get("threshold"),
            "learn_beta": cfg.get("learn_beta"),
            "learn_threshold": cfg.get("learn_threshold"),
        },
        "layers": [
            {"name": name, "shape": list(p.shape)}
            for name, p in model.named_parameters()
            if p.dim() >= 2
        ],
    }
    encoder_state = pipeline.encoder.get_state() if pipeline.encoder is not None else None
    deployment = {
        "classes": labels,
        "device": device,
        "host_side_stages": ["preprocess", "features", "spike_encode", "decode"],
        "device_side_stages": ["snn"],
        "quantization": {"bits": bits, "scheme": qinfo["mode"], "activations": "float32"},
        "parity_reference": {"logits_shape": list(ref.shape), "tolerance": 1e-4},
        "artefacts": ["topology.json", "quantization.json", "encoder.json"],
        "note": "spike trains enter as (batch, time, features); class scores leave as (batch, classes)",
    }

    (out_dir / "topology.json").write_text(json.dumps(topology, indent=2))
    (out_dir / "quantization.json").write_text(json.dumps(qinfo, indent=2))
    (out_dir / "encoder.json").write_text(json.dumps(encoder_state, indent=2, default=str))
    (out_dir / "deployment.json").write_text(json.dumps(deployment, indent=2))
    return deployment
