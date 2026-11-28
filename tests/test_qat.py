"""Quantisation-aware training: grid fidelity, straight-through gradient, effect."""

from __future__ import annotations

import numpy as np
import torch

from neuroaudio._core.deploy.qat import (
    FakeQuantLinear,
    QATConfig,
    qat_finetune,
    quantization_grid,
)
from neuroaudio._core.models.snn import SNNConfig, SNNModel


def _setup():
    torch.manual_seed(0)
    model = SNNModel(SNNConfig(input_dim=8, num_classes=4, hidden=(16, 8), time_slices=1,
                               backend="native"))
    g = torch.Generator().manual_seed(2)
    x = (torch.rand(48, 12, 8, generator=g) > 0.5).float()
    y = torch.randint(0, 4, (48,), generator=g)
    model.calibrate_activity(x[:16])
    return model, x, y


def test_fake_quant_weights_land_on_the_integer_grid():
    linear = torch.nn.Linear(6, 5, bias=True)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(5, 6))
    fake = FakeQuantLinear(linear, bits=8, per_channel=True)
    q = fake.quantized_weight().detach()
    scale = fake.last_scale
    steps = (q / scale[:, None]).round()
    assert torch.allclose(q, steps * scale[:, None], atol=1e-6)
    assert steps.abs().max() <= 127


def test_straight_through_gradient_reaches_the_float_weight():
    linear = torch.nn.Linear(4, 3, bias=False)
    fake = FakeQuantLinear(linear, bits=4)
    out = fake(torch.ones(2, 4)).sum()
    out.backward()
    assert fake.weight.grad is not None
    assert torch.isfinite(fake.weight.grad).all()
    assert fake.weight.grad.abs().sum() > 0


def test_quantization_grid_reports_per_layer_scale():
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    grid = quantization_grid(model, bits=8)
    assert set(grid) == {"0.weight", "1.weight"}
    assert all(v > 0 for v in grid.values())


def test_qat_finetune_returns_a_keeper_model():
    model, x, y = _setup()
    before = model(x).argmax(1)
    info = qat_finetune(model, x, y, x, y, QATConfig(epochs=2, patience=0, lr=1e-3))
    after = model(x).argmax(1)
    assert info["best_epoch"] >= 1
    assert len(info["history"]["train_loss"]) <= 2
    assert info["train_acc_after"] >= 0.0
    # the checkpoint keeps plain Linear layers (portable float storage)
    linear_types = {type(m) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    assert linear_types == {torch.nn.Linear}
    assert before.shape == after.shape
    assert np.isfinite(info["train_acc_after"])


def test_qat_keeps_accuracy_close_to_the_float_baseline():
    model, x, y = _setup()
    info = qat_finetune(model, x, y, x, y, QATConfig(epochs=3, patience=0, lr=1e-3, bits=8))
    assert info["train_acc_after"] >= info["train_acc_before"] - 0.15
    assert info["config"]["bits"] == 8


def test_qat_updates_persist_after_restore():
    """The fine-tuned weights must survive the swap back to plain Linears."""
    model, x, y = _setup()
    before = [p.detach().clone() for p in model.parameters()]
    qat_finetune(model, x, y, x, y, QATConfig(epochs=2, patience=0, lr=3e-3))
    after = [p.detach() for p in model.parameters()]
    changed = sum(1 for a, b in zip(before, after) if not torch.allclose(a, b))
    assert changed > 0
