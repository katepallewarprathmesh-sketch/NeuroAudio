"""Computational and neuromorphic profiling (spec §5.2).

Measured here (honest, on the actual machine):
  * parameter count and model footprint (float32 weights + buffers),
  * inference latency / throughput, measured on *pre-extracted features*
    (profiling inference separately from preprocessing),
  * measured peak RSS around a full evaluation pass.

Analytical (documented, not measured energy):
  * synaptic operations (SynOps) and neuron updates for the SNN,
  * MACs for the ANN.

Spike count is **not** energy: an SNN with fewer spikes does not automatically
use less energy on every processor. Energy claims require measured hardware or
a documented estimation model; none is made here.
"""

from __future__ import annotations

import gc
import platform
import resource
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

__all__ = ["measure_model", "measure_latency", "peak_rss_mb", "snn_activity"]


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    return usage / (1024 * 1024) if platform.system() == "Darwin" else usage / 1024.0


def measure_model(model: torch.nn.Module) -> dict:
    params = {n: p for n, p in model.named_parameters()}
    n_params = sum(p.numel() for p in params.values())
    weight_bytes = sum(p.numel() * p.element_size() for p in params.values())
    buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "parameters": int(n_params),
        "weight_mb": round((weight_bytes + buffers) / 1e6, 4),
        "trainable_parameters": int(sum(p.numel() for p in params.values() if p.requires_grad)),
    }


@torch.no_grad()
def measure_latency(
    step: Callable[[], torch.Tensor],
    warmup: int = 3,
    repeats: int = 20,
) -> dict:
    """Time repeated calls of ``step`` (a batch pre-loaded in memory)."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for _ in range(warmup):
        step()
    gc.collect()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        step()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "throughput_samples_per_s": None,  # filled by the caller, which knows the batch
    }


@torch.no_grad()
def snn_activity(model, spikes: torch.Tensor) -> dict:
    """SynOps, neuron updates and firing rates from one forward pass.

    SynOps are counted exactly as *fan-in x input spikes* per synaptic layer
    (the standard convention for event-driven hardware): a spike routed through
    a Linear(in, out) layer costs ``in`` synaptic operations.
    """
    out = model(spikes, return_output=True)
    batch = out.batch
    dims = model._dims()
    fan_in = [fc.in_features for fc in model.fc]
    fan_out = [fc.out_features for fc in model.fc]
    layer_spikes = out.layer_spikes + [out.readout_spikes]

    synops = 0.0
    input_activity = out.input_spikes
    for l, n_in in enumerate(fan_in):
        synops += n_in * input_activity
        input_activity = layer_spikes[l]
    neuron_updates = int(sum(dims) * batch * out.timesteps)
    ann_macs = float(sum(f * o for f, o in zip(fan_in, fan_out)) * batch * out.timesteps)
    return {
        "total_spikes": out.total_spikes,
        "neuron_updates": neuron_updates,
        "mean_firing_rate": out.total_spikes / max(neuron_updates, 1),
        "synops": float(synops),
        "ann_equivalent_macs": ann_macs,
        "synops_over_macs": float(synops / max(ann_macs, 1.0)),
        "batch": int(batch),
        "timesteps": int(out.timesteps),
    }
