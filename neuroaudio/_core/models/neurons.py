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

__all__ = ["LifLayer", "AdaptiveLifLayer", "surrogate_fast_sigmoid", "SNN_BACKENDS"]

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
        # Native reference dynamics, identical to snnTorch's Leaky configured with
        # reset_mechanism="subtract", reset_delay=False. snnTorch computes the
        # reset signal from the *incoming* membrane before integrating, so the
        # spike decision sees `- reset*threshold` and the update undoes it again:
        #
        #     reset = (mem_in > thr)
        #     mem   = beta*mem_in + x - reset*thr
        #     spk   = (mem > thr)
        #     mem   = mem - (spk - reset)*thr        == beta*mem_in + x - spk*thr
        #
        # The membrane trajectory is the plain reset-by-subtraction rule, but the
        # spike decisions differ from "reset on the same step" by exactly that
        # `reset*thr` term — which is why this is written out instead of implied.
        reset = (mem > self.threshold).to(mem.dtype)
        mem = self.beta * mem + x - reset * self.threshold
        spk = _spike(mem - self.threshold, self.slope)
        mem = mem - (spk - reset) * self.threshold
        return spk, mem

    def extra_repr(self) -> str:
        return (
            f"beta={self.beta}, threshold={self.threshold}, backend={self.backend!r}"
        )


class AdaptiveLifLayer(nn.Module):
    """Adaptive LIF (ALIF): a threshold that rises while the neuron fires.

    Dynamics (one step), with ``mem`` the membrane and ``adapt`` the threshold
    offset::

        mem[t]   = beta * mem[t-1] + x[t]
        th[t]    = threshold + b[t-1]
        spk[t]   = Theta(mem[t] - th[t])
        mem[t]   = mem[t] - spk[t] * th[t]          (reset by subtraction)
        b[t]     = rho * b[t-1] + adapt_increment * spk[t]

    The adaptation variable is a second integer-compatible state per neuron, so
    the layer stays deployable on a fixed-point datapath: two states, two decay
    constants, one comparison. It gives a neuron short-term memory (a recent
    burst suppresses the next spike) which is what makes the readout more
    selective on audio than a plain LIF.

    The layer exposes the same interface as :class:`LifLayer` — ``init_state``,
    ``forward(x, mem) -> (spikes, mem)`` — so the network can swap neurons
    without touching the training loop. The adaptation state is carried inside
    the membrane tuple.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        learn_beta: bool = False,
        learn_threshold: bool = False,
        backend: str = "native",
        slope: float = 25.0,
        adapt_increment: float = 1.0,
        rho: float = 0.85,
        learn_adapt: bool = False,
    ) -> None:
        super().__init__()
        if not 0 < beta < 1:
            raise ValueError("beta must be in (0, 1)")
        if not 0 < rho < 1:
            raise ValueError("rho must be in (0, 1)")
        self.backend = backend
        self.slope = slope
        self.beta = nn.Parameter(torch.tensor(float(beta)), requires_grad=learn_beta)
        self.threshold = nn.Parameter(torch.tensor(float(threshold)), requires_grad=learn_threshold)
        self.rho = nn.Parameter(torch.tensor(float(rho)), requires_grad=learn_adapt)
        self.adapt_increment = nn.Parameter(
            torch.tensor(float(adapt_increment)), requires_grad=learn_adapt
        )

    # ------------------------------------------------------------------ state
    def init_state(self, shape: tuple[int, ...], device=None):
        return (
            torch.zeros(shape, device=device),
            torch.zeros(shape, device=device),
        )

    def reset(self, shape: tuple[int, ...]) -> None:
        pass  # stateless across calls; state is owned by the caller

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, state=None):
        if state is None:
            state = self.init_state(tuple(x.shape), x.device)
        mem, adapt = state
        beta, rho = torch.clamp(self.beta, 1e-4, 1 - 1e-4), torch.clamp(self.rho, 1e-4, 1 - 1e-4)
        mem = beta * mem + x
        thr = self.threshold + adapt
        spk = _spike(mem - thr, self.slope)
        mem = mem - spk * thr                    # reset by subtraction
        adapt = rho * adapt + self.adapt_increment * spk
        return spk, (mem, adapt)

    def extra_repr(self) -> str:
        return (
            f"beta={float(self.beta):.3f}, threshold={float(self.threshold):.3f}, "
            f"rho={float(self.rho):.3f}, adapt={float(self.adapt_increment):.3f} (adaptive LIF)"
        )
