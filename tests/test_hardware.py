"""Hardware-aware accounting: memory, SynOps, latency, energy, sparse masks."""

from __future__ import annotations

import numpy as np
import torch

from neuroaudio._core.deploy.hardware import (
    EnergyModel,
    SparseConnectivity,
    energy_report,
    hardware_document,
    latency_report,
    memory_report,
    synop_report,
)
from neuroaudio._core.models.snn import SNNConfig, SNNModel


def _model(neuron: str = "lif") -> SNNModel:
    torch.manual_seed(0)
    m = SNNModel(SNNConfig(input_dim=8, num_classes=4, hidden=(10, 6), time_slices=1,
                           neuron=neuron))
    spikes = (torch.rand(4, 12, 8) > 0.5).float()
    m.calibrate_activity(spikes)
    m.eval()
    return m


def test_memory_counts_weights_and_state():
    doc = memory_report(_model(), state_bits=16, weight_bits=8)
    params = doc["parameters"]
    assert params == sum(p.numel() for p in _model().parameters())
    assert doc["weight_bytes"]["int"] < doc["weight_bytes"]["float32"]
    # membrane covers every spiking layer, readout included
    assert doc["state_bytes_per_inference"]["membrane"] == (10 + 6 + 4) * 16 / 8
    assert doc["state_bytes_per_inference"]["adaptation"] == 0.0
    assert doc["state_bytes_per_inference"]["total"] == (10 + 6 + 4) * 16 / 8 + (10 + 6 + 4) / 8


def test_adaptive_state_is_accounted_for():
    doc = memory_report(_model("adaptive"), state_bits=16)
    assert doc["state_bytes_per_inference"]["adaptation"] == (10 + 6 + 4) * 16 / 8


def test_synops_dense_bound_and_event_driven_bound():
    model = _model()
    dense = synop_report(model, {"timesteps": 12})
    assert dense["event_driven_synaptic_operations"] is None if "event_driven_synaptic_operations" in dense else True
    assert dense["neuron_updates"] == (10 + 6) * 12
    measured = synop_report(model, {"timesteps": 12, "spikes_per_sample": 90.0})
    assert measured["firing_rate"] == round(90.0 / 192.0, 4)
    assert measured["event_driven_synaptic_operations"] < dense["dense_synaptic_operations"]
    assert 0.0 < measured["savings_vs_dense"] < 1.0


def test_latency_report_shape():
    model = _model()
    doc = latency_report(model, torch.zeros(3, 12, 8), repeats=3)
    assert doc["batch"] == 3
    assert doc["mean_ms_per_sample"] >= 0
    assert doc["throughput_samples_per_s"] > 0


def test_energy_scales_with_cost_model_and_activity():
    base = {"dense_synaptic_operations": 1000, "neuron_updates": 100,
            "event_driven_synaptic_operations": 250}
    cheap = energy_report(base, EnergyModel(ac_pj=0.5))
    pricey = energy_report(base, EnergyModel(ac_pj=1.0))
    assert pricey["event_driven_pj"] > cheap["event_driven_pj"]
    assert cheap["event_driven_pj"] < cheap["dense_event_pj"]
    assert cheap["energy_is_estimate"] is True


def test_sparse_connectivity_masks_are_applied():
    weights = [np.ones((4, 5)), np.ones((2, 4))]
    sparse = SparseConnectivity.random([w.shape for w in weights], density=0.5, seed=0)
    masked = sparse.apply(weights)
    zero_fraction = float(1 - masked[0].mean())
    assert 0.3 < zero_fraction < 0.7
    assert masked[1].shape == (2, 4)


def test_full_hardware_document_labels_its_claims():
    model = _model()
    doc = hardware_document(model, torch.zeros(4, 12, 8), activity={"spikes_per_sample": 50.0},
                            repeats=2)
    for key in ("memory", "compute", "latency", "energy", "quantization"):
        assert key in doc
    assert doc["energy"]["energy_is_estimate"] is True
    assert doc["latency"]["kind"] == "measured"
    assert "estimated" in doc and "measured" in doc and "simulated" in doc
