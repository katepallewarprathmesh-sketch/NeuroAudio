"""Resource budget derived from a checkpoint manifest."""

from __future__ import annotations

from tools.resource_estimate import estimate_from_manifest

MANIFEST = {
    "architecture": "snn",
    "encoder_config": {"encoder": "population", "steps": 50},
    "model_config": {"input_dim": 12, "hidden": [8, 4], "num_classes": 3},
}


def test_geometry_matches_the_manifest():
    doc = estimate_from_manifest(MANIFEST)
    assert doc["widths"] == [12, 8, 4, 3]
    assert doc["timesteps"] == 50
    assert [layer["name"] for layer in doc["layers"]] == ["hidden1", "hidden2", "readout"]


def test_parameter_and_storage_accounting():
    doc = estimate_from_manifest(MANIFEST, weight_bits=8)
    expected = (12 * 8 + 8) + (8 * 4 + 4) + (4 * 3 + 3)
    assert doc["parameter_count"] == expected
    assert doc["storage"]["weight_kb_int"] < doc["storage"]["weight_kb_fp32"]
    assert doc["storage"]["activation_bytes_per_step"] == 12 + 8 + 4 + 3


def test_updates_and_synops_scale_with_steps():
    short = estimate_from_manifest(MANIFEST, steps=10)
    long = estimate_from_manifest(MANIFEST, steps=20)
    assert long["per_inference"]["neuron_updates"] == 2 * short["per_inference"]["neuron_updates"]
    assert long["per_inference"]["dense_synaptic_operations"] == 2 * short[
        "per_inference"]["dense_synaptic_operations"]
    assert short["per_inference"]["neuron_updates"] == (8 + 4) * 10


def test_measured_activity_cuts_the_event_budget():
    doc = estimate_from_manifest(MANIFEST, neurons_per_sample=24)
    dense = doc["per_inference"]["dense_synaptic_operations"]
    event = doc["per_inference"]["event_driven_synaptic_operations"]
    assert event < dense
    # 24 spikes over 600 hidden membrane updates
    assert doc["per_inference"]["measured_spike_rate"] == 0.04
    assert 0.95 <= doc["per_inference"]["activity_savings_vs_dense"] <= 0.97


def test_no_activity_means_no_event_claim():
    doc = estimate_from_manifest(MANIFEST)
    assert doc["per_inference"]["event_driven_synaptic_operations"] is None
