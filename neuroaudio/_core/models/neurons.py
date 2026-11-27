"""Spiking neuron primitives.

The SNN model depends on a *minimal* interface — ``layer(x) -> (spikes, mem)``
plus state init/reset — so the network is portable across back-ends:

* ``backend="snntorch"`` (default): wraps :class:`snntorch.Leaky`, the library
  used by the initial implementation (spec §4.6);
* ``backend="native"``: a small in-house LIF with a fast-sigmoid surrogate
  gradient, used when snnTorch is unavailable and as the reference the unit
  tests check the slnTorch path against.

Both implement the same discrete leaky integrate-and-fire dynamics, with the
reset convention snnTorch uses by default (reset by subtraction, applied on the
same step as the spike):

    mem[t+1] = beta * mem[t] + x[t]                    (leaky integration)
    spk[t+1] = Theta(mem[t+1] - threshold)             (fire)
    mem[t+1] = mem[t+1] - spk[t+1] * threshold         (reset by subtraction)

``snn.Leaky`` is instantiated with ``reset_mechanism="subtract"`` and
``reset_delay=False`` so the numpy/torch reference and the library path produce
*identical* spike trains (checked in ``tests/test_models.py``).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

__all__ = ["LifLayer", "surrogate_fast_sigmoid", "SNN_BACKENDS"]

SNN_BACKENDS = ("snntorch", "native")


def surrogate_fast_sigmoid(x: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    """Heaviside forward, fast-sigmoid derivative (Zenke & Ganguli 2018)."""
    return (x > 0).to(x.dtype)


class _SurrogateFastSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, slope: float) -> torch.Tensor:  # noqa: D401
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # noqa: D401
        (x,) = ctx.saved_tensors
        slope = ctx.slope
        grad = grad_output / (1.0 + slope * x.abs()) ** 2
        return grad, None


def _spike(x: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    return _SurrogateFastSigmoid.apply(x, slope)


class LifLayer(nn.Module):
    """Leaky integrate-and-fire layer with selectable back-end.

    Parameters
    ----------
    beta: membrane decay constant in [0, 1).
    threshold: firing threshold.
    learn_beta / learn_threshold: make the parameters trainable.
    backend: ``"snntorch"`` or ``"native"``.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        learn_beta: bool = False,
        learn_threshold: bool = False,
        backend: str = "snntorch",
        slope: float = 25.0,
    ) -> None:
        super().__init__()
        if beta <= 0 or beta >= 1:
            raise ValueError("beta must be in (0, 1)")
        self.backend = backend if backend in SNN_BACKENDS else "native"
        self.slope = slope
        self._learn_beta = learn_beta
        self._learn_threshold = learn_threshold
        self.beta = beta
        self.threshold = threshold
        self._impl: nn.Module | None = None
        self._make_impl()

    def _make_impl(self) -> None:
        if self.backend == "snntorch":
            try:
                import snntorch as snn

                self._impl = snn.Leaky(
                    beta=self.beta,
                    threshold=self.threshold,
                    learn_beta=self._learn_beta,
                    learn_threshold=self._learn_threshold,
                    reset_mechanism="subtract",
                    reset_delay=False,
                )
                return
            except Exception:  # noqa: BLE001 - gracefully fall back
                self.backend = "native"
        self._impl = None

    # ------------------------------------------------------------------ state
    def init_state(self, shape: tuple[int, ...], device=None) -> torch.Tensor:
        if self._impl is not None:
            return self._impl.init_leaky()
        return torch.zeros(shape, device=device)

    def reset(self, shape: tuple[int, ...]) -> None:
        pass  # stateless across calls; membrane state is owned by the caller

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, mem: torch.Tensor | None = None):
        if mem is None:
            mem = self.init_state(tuple(x.shape), x.device)
        if self._impl is not None:
            return self._impl(x, mem)
        # Native reference dynamics, identical to snnTorch's Leaky with
        # reset_mechanism="subtract", reset_delay=False.
        mem = self.beta * mem + x
        spk = _spike(mem - self.threshold, self.slope)
        mem = mem - spk * self.threshold  # reset by subtraction
        return spk, mem

    def extra_repr(self) -> str:
        return (
            f"beta={self.beta}, threshold={self.threshold}, backend={self.backend!r}"
        )
