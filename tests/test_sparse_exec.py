"""Event-driven execution: parity with the dense reference and honest work counts."""

from __future__ import annotations

import numpy as np
import torch

from neuroaudio._core.deploy.sparse_exec import (
    SparseEngine,
    compare_execution,
    dense_forward,
    sparse_forward,
)
from neuroaudio._core.models.snn import SNNConfig, SNNModel


def _model(**kw) -> SNNModel:
    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=8, num_classes=4, hidden=(10, 6), time_slices=1,
                               backend="native", **kw))
    spikes = (torch.rand(6, 12, 8) > 0.5).float()
    model.calibrate_activity(spikes)
    model.eval()
    return model


def _spikes(n: int = 6) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return (torch.rand(n, 12, 8, generator=g) > 0.5).float()


def test_event_driven_matches_the_dense_reference():
    model = _model()
    x = _spikes()
    ref = dense_forward(model, x)
    for mode in ("gather", "union", "auto"):
        out = SparseEngine(model, mode=mode).forward(x, sparse=True).logits
        assert np.abs(out - ref).max() < 1e-4
        assert (out.argmax(1) == ref.argmax(1)).mean() == 1.0


def test_engine_reproduces_the_model_without_sparsity():
    """The engine's own dense path is a faithful re-implementation."""
    model = _model()
    x = _spikes()
    ref = dense_forward(model, x)
    dense = SparseEngine(model).forward(x, sparse=False)
    assert np.abs(dense.logits - ref).max() < 1e-4


def test_work_is_counted_from_actual_spikes():
    model = _model()
    x = _spikes()
    result = SparseEngine(model, mode="union").forward(x)
    assert result.synaptic_events < result.dense_synapses
    assert 0.0 < result.active_fraction < 1.0
    # a silent input must cost nothing: no presynaptic spikes, no synaptic events
    silent = torch.zeros_like(x)
    idle = SparseEngine(model).forward(silent)
    assert idle.synaptic_events == 0


def test_sparse_shapes_and_counts_scale_with_batch():
    model = _model()
    single = SparseEngine(model).forward(_spikes(2))
    double = SparseEngine(model).forward(_spikes(4))
    assert double.logits.shape[0] == 4
    assert double.synaptic_events > single.synaptic_events
    assert double.dense_synapses == 2 * single.dense_synapses


def test_convenience_wrapper_matches_engine():
    model = _model()
    x = _spikes()
    assert np.allclose(sparse_forward(model, x), SparseEngine(model).forward(x).logits, atol=1e-6)


def test_compare_execution_reports_parity_work_and_latency():
    model = _model()
    x = _spikes(8)
    labels = np.random.default_rng(0).integers(0, 4, size=8)
    doc = compare_execution(model, x, labels=labels, repeats=1)
    assert doc["parity"]["agreement_with_dense"] == 1.0
    assert doc["work"]["synaptic_events"] < doc["work"]["dense_synapses"]
    assert set(doc["latency_ms"]) >= {"pytorch_dense_model", "event_driven"}
    assert doc["accuracy"]["dense"] == doc["accuracy"]["event_driven"]


def test_gather_and_union_agree_on_events():
    model = _model()
    x = _spikes()
    a = SparseEngine(model, mode="gather").forward(x)
    b = SparseEngine(model, mode="union").forward(x)
    assert a.synaptic_events == b.synaptic_events
    assert np.abs(a.logits - b.logits).max() < 1e-9


def test_engine_honours_temporal_pooling():
    """Checkpoints ship with late-step pooling; the engine must match it."""
    model = _model(temporal_pooling="last")
    x = _spikes()
    assert np.abs(SparseEngine(model).forward(x, sparse=False).logits
                  - dense_forward(model, x)).max() < 1e-4


def test_break_even_sweep_is_monotonic_in_density():
    model = _model()
    rows = SparseEngine(model).break_even(_spikes(4), fractions=(1.0, 0.3), repeats=1)
    assert [r["input_kept"] for r in rows] == [1.0, 0.3]
    assert rows[1]["active_fraction"] < rows[0]["active_fraction"]
    assert all(r["speedup"] > 0 for r in rows)
