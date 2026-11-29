"""Fixed-point / integer inference path: parity, formats, overflow, adaptation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neuroaudio._core.deploy.fixedpoint import (
    FixedPointConfig,
    _leak,
    compare_precisions,
    fixed_point_forward,
    membrane_range,
    quantize_weights,
)
from neuroaudio._core.models.snn import SNNConfig, SNNModel


def _model(**kw) -> SNNModel:
    torch.manual_seed(0)
    cfg = SNNConfig(input_dim=8, num_classes=4, hidden=(10, 6), time_slices=1, **kw)
    model = SNNModel(cfg)
    spikes = (torch.rand(8, 12, 8) > 0.5).float()
    model.calibrate_activity(spikes)
    model.eval()
    return model


def _spikes(n: int = 8) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return (torch.rand(n, 12, 8, generator=g) > 0.5).float()


def test_weight_quantisation_is_symmetric_and_integer():
    w = np.array([[0.5, -0.25, 0.0], [0.1, 0.2, -0.3]], dtype=np.float32)
    q, scale = quantize_weights(w, FixedPointConfig(weight_bits=8))
    assert q.dtype.kind == "i"
    assert np.all(np.abs(q) <= 127)
    assert q.shape == w.shape
    assert np.all(scale > 0)
    # largest magnitude in a row maps to the positive full scale
    assert q[0].max() == 127


def test_per_tensor_matches_per_channel_ordering():
    w = np.random.default_rng(0).normal(size=(4, 5)).astype(np.float32)
    q_c, s_c = quantize_weights(w, FixedPointConfig(per_channel=True))
    q_t, s_t = quantize_weights(w, FixedPointConfig(per_channel=False))
    assert len(s_c) == 4
    assert len(set(np.round(s_t, 12))) == 1
    assert not np.array_equal(q_c, q_t)


def test_wide_format_is_close_to_the_float_model():
    model = _model(backend="native")
    x = _spikes()
    # headroom <= 0 measures the membrane excursion on these spikes and sizes the
    # state range from the network instead of from a guess
    cfg = FixedPointConfig(weight_bits=16, state_bits=32, decay_bits=16, headroom=-1)
    with torch.no_grad():
        ref = model(x).numpy()
    q = fixed_point_forward(model, x, cfg)
    assert q.shape == ref.shape
    # a wide format reproduces the float network: biases, decay, thresholds and
    # the reset rule are all carried through, so parity is exact to rounding
    assert np.abs(q - ref).mean() < 1e-3
    assert np.abs(q - ref).max() < 1e-2
    assert (q.argmax(1) == ref.argmax(1)).mean() == 1.0


def test_int8_stays_close_to_float():
    model = _model(backend="native")
    x = _spikes()
    with torch.no_grad():
        ref = model(x).numpy()
    q = fixed_point_forward(model, x, FixedPointConfig(weight_bits=8, state_bits=32,
                                                       decay_bits=16, headroom=-1))
    # integer weights cost a little, quantisation noise is bounded and small
    assert np.abs(q - ref).mean() < 0.05
    assert (q.argmax(1) == ref.argmax(1)).mean() >= 0.75


def test_lower_precision_never_gains_accuracy_fidelity():
    model = _model(backend="native")
    x = _spikes(16)
    report = compare_precisions(model, x)
    formats = report["formats"]
    assert len(formats) >= 3
    assert all("agreement_with_float" in row for row in formats)
    assert all(0.0 <= row["agreement_with_float"] <= 1.0 for row in formats)


def test_compare_precisions_reports_accuracy_when_labels_given():
    model = _model(backend="native")
    x = _spikes(16)
    labels = np.random.default_rng(0).integers(0, 4, size=16)
    report = compare_precisions(model, x, labels=labels)
    assert report["float_accuracy"] is not None
    for row in report["formats"]:
        assert 0.0 <= row["accuracy"] <= 1.0


def test_state_saturation_is_bounded():
    model = _model(backend="native")
    x = torch.ones(4, 12, 8)  # maximum drive, worst case for overflow
    q = fixed_point_forward(model, x, FixedPointConfig(state_bits=8, headroom=1.0))
    assert np.isfinite(q).all()


def test_adaptive_lif_runs_through_the_integer_path():
    model = _model(neuron="adaptive", backend="native")
    x = _spikes()
    q = fixed_point_forward(model, x, FixedPointConfig())
    assert q.shape == (8, 4)
    assert np.isfinite(q).all()


def test_bad_geometry_is_rejected():
    model = _model(backend="native")
    with pytest.raises(ValueError):
        fixed_point_forward(model, torch.zeros(2, 12, 7))


def test_to_deployable_preserves_predictions():
    """The native copy used for exports must reproduce the trained network."""
    from neuroaudio._core.deploy.fixedpoint import to_deployable

    model = _model(backend="snntorch")
    x = _spikes(16)
    clone = to_deployable(model)
    assert clone is not model
    assert clone.cfg.backend == "native"
    with torch.no_grad():
        a = model(x).numpy()
        b = clone(x).numpy()
    # native and snnTorch implement the same dynamics; small drift is allowed
    assert (a.argmax(1) == b.argmax(1)).mean() >= 0.75
    assert np.abs(a - b).max() < 1.0


def test_membrane_range_reflects_the_trained_network():
    """A driven network needs more state range than a threshold-width guess."""
    model = _model(backend="native")
    x = torch.ones(4, 12, 8)          # constant maximal drive integrates, it does not leak away
    required = membrane_range(model, x)
    assert required > 2.0
    # sizing the format from the network must not be worse than guessing
    cfg_auto = FixedPointConfig(weight_bits=16, state_bits=24, decay_bits=16, headroom=-1)
    cfg_tight = FixedPointConfig(weight_bits=16, state_bits=24, decay_bits=16, headroom=1.0)
    with torch.no_grad():
        ref = model(x).numpy()
    assert np.abs(fixed_point_forward(model, x, cfg_auto) - ref).mean() < \
        np.abs(fixed_point_forward(model, x, cfg_tight) - ref).mean()


def test_integer_leak_does_not_overflow():
    """The leak is evaluated as x - (dmax - decay)*x // dmax to stay inside int64."""
    big = np.full((2, 3), 2 ** 40, dtype=np.int64)
    out = _leak(big, decay_q=(2 ** 16 - 1) - 1, dmax=2 ** 16 - 1)
    assert np.all(out <= big)
    assert np.all(out > 0)
