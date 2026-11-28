"""Sparsity shaping: penalty wiring, activity accounting, controller behaviour."""

from __future__ import annotations

import torch

from neuroaudio._core.models.snn import SNNConfig, SNNModel
from neuroaudio._core.models.sparsity import (
    SparsityConfig,
    SparsityController,
    activity_report,
    spike_penalty,
)


def _output(batch=4):
    """A calibrated model on random spikes, so hidden layers actually fire."""
    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=16, num_classes=5, hidden=(12,), time_slices=1))
    spikes = (torch.rand(batch, 6, 16) > 0.5).float()
    model.calibrate_activity(spikes)
    return model(spikes, return_output=True)


def test_zero_penalty_is_a_no_op():
    out = _output()
    assert float(spike_penalty(out, SparsityConfig(penalty=0.0))) == 0.0


def test_penalty_grows_with_activity():
    out = _output()
    low = float(spike_penalty(out, SparsityConfig(penalty=1.0)))
    high = float(spike_penalty(out, SparsityConfig(penalty=10.0)))
    assert high > 0.0 and high >= low >= 0.0


def test_activity_report_has_rates_and_counters():
    rep = activity_report(_output())
    assert rep["neuron_updates"] > 0
    assert 0.0 <= rep["firing_rate"] <= 1.0
    assert rep["spikes"] >= 0.0
    assert any(k.startswith("layer") for k in rep)


def test_controller_moves_penalty_towards_target():
    ctrl = SparsityController(target_rate=0.05, penalty=1e-2, tolerance=0.01)
    p_high = ctrl.observe(0.9)      # far too active -> penalty up
    p_low = ctrl.observe(0.0)       # silent -> penalty down
    assert p_high > 1e-2
    assert p_low < p_high
    assert len(ctrl.history) == 2
    assert isinstance(ctrl.config(), SparsityConfig)


def test_controller_holds_inside_the_band():
    ctrl = SparsityController(target_rate=0.05, penalty=0.5, tolerance=0.02, step=2.0)
    assert ctrl.observe(0.05) == 0.5


def test_train_config_serialises_sparsity_and_wires_the_penalty():
    from neuroaudio._core.models.training import TrainConfig, fit_snn

    cfg = TrainConfig(epochs=2, batch_size=8, patience=0,
                      sparsity=SparsityConfig(penalty=0.05, target_rate=0.1))
    assert cfg.as_dict()["sparsity"]["penalty"] == 0.05

    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=16, num_classes=5, hidden=(12,), time_slices=1))
    x = (torch.rand(16, 6, 16) > 0.5).float()
    y = torch.randint(0, 5, (16,))
    history, info = fit_snn(model, x, y, x, y, cfg)
    assert info["config"]["sparsity"]["penalty"] == 0.05
    assert len(history["train_loss"]) == 2
