"""Spike encoding (spec §4.4).

Turns audio features ``(channels, frames)`` into binary spike trains
``(steps, neurons)``. Two backends share one interface:

* native NumPy encoders in this module (always available): ``rate``,
  ``latency``, ``population``, ``delta``, plus ``threshold``;
* :class:`Sensor2SpikeEncoder`, an adapter over the external **Sensor2Spike**
  package (``pip install git+https://github.com/katepallewarprathmesh-sketch/sensor2spike``),
  which exposes the same four algorithms (and a multi-objective autotuner).

Interface::

    enc = build_encoder({"encoder": "latency", "steps": 100})
    enc.fit(train_features)            # (N, C, T) — learns ranges from TRAIN data only
    spikes = enc.encode(features)      # (N, steps, neurons) uint8 {0,1}
    enc.num_neurons, enc.config(), enc.get_state(), enc.from_state(...)

The SNN model never sees the encoder internals, so new coding schemes can be
added through ``register_encoder`` without touching model code.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

import numpy as np

__all__ = [
    "SpikeEncoder",
    "RateEncoder",
    "LatencyEncoder",
    "PopulationEncoder",
    "DeltaEncoder",
    "ThresholdEncoder",
    "EventEncoder",
    "Sensor2SpikeEncoder",
    "build_encoder",
    "register_encoder",
    "list_encoders",
    "spike_statistics",
    "ENCODERS",
]

ENCODERS: dict[str, type["SpikeEncoder"]] = {}


def register_encoder(cls: type["SpikeEncoder"]) -> type["SpikeEncoder"]:
    ENCODERS[cls.name] = cls
    return cls


def list_encoders() -> list[dict[str, str]]:
    return [
        {"name": name, "description": cls.description} for name, cls in sorted(ENCODERS.items())
    ]


class SpikeEncoder(abc.ABC):
    """Common contract for spike encoders."""

    name: ClassVar[str] = "base"
    description: ClassVar[str] = "Base encoder"

    def __init__(self, steps: int = 100, seed: int | None = 0) -> None:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        self.steps = int(steps)
        self.seed = seed
        self._fitted = False
        self.feature_min_: np.ndarray | None = None
        self.feature_max_: np.ndarray | None = None

    # ------------------------------------------------------------------ fitting
    def fit(self, features: np.ndarray) -> "SpikeEncoder":
        """Learn per-channel value ranges from the training features only."""
        x = _as_nchw(features)
        self.feature_min_ = x.min(axis=(0, 2)).astype(np.float32)  # (C,)
        self.feature_max_ = x.max(axis=(0, 2)).astype(np.float32)
        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{self.name}: call fit() on training features first")

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Min-max scale channels into [0, 1] using the *training* range."""
        self._require_fitted()
        assert self.feature_min_ is not None and self.feature_max_ is not None
        span = self.feature_max_ - self.feature_min_
        span = np.where(span < 1e-9, 1.0, span).astype(np.float32)
        y = (x - self.feature_min_[None, :, None]) / span[None, :, None]
        return np.clip(y, 0.0, 1.0)

    # ----------------------------------------------------------------- encoding
    def encode(self, features: np.ndarray) -> np.ndarray:
        """Encode ``(N, C, T)`` features to ``(N, steps, neurons)`` uint8 spikes."""
        self._require_fitted()
        x = self.normalize(_as_nchw(features))
        rng = np.random.default_rng(self.seed)
        out = np.empty((x.shape[0], self.steps, self.num_neurons), dtype=np.uint8)
        for i in range(x.shape[0]):
            out[i] = self._encode_one(x[i], rng).astype(np.uint8)
        return out

    @abc.abstractmethod
    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Encode one ``(C, T)`` sample into ``(steps, neurons)``."""

    # ---------------------------------------------------------------------- misc
    @property
    @abc.abstractmethod
    def num_neurons(self) -> int:
        ...

    def config(self) -> dict[str, Any]:
        return {"encoder": self.name, "steps": self.steps, "seed": self.seed}

    def get_state(self) -> dict[str, Any]:
        state = self.config()
        state["feature_min"] = None if self.feature_min_ is None else self.feature_min_.tolist()
        state["feature_max"] = None if self.feature_max_ is None else self.feature_max_.tolist()
        state["fitted"] = self._fitted
        return state

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "SpikeEncoder":
        payload = dict(state)
        enc = cls(**{k: v for k, v in payload.items()
                     if k in _init_params(cls) and k in {"steps", "seed"} | _extra_params(cls, payload)})
        fmin, fmax = payload.get("feature_min"), payload.get("feature_max")
        if fmin is not None:
            enc.feature_min_ = np.asarray(fmin, np.float32)
            enc.feature_max_ = np.asarray(fmax, np.float32)
            enc._fitted = bool(payload.get("fitted", True))
        return enc


def _init_params(cls: type) -> set[str]:
    import inspect

    sig = inspect.signature(cls.__init__)
    return {k for k in sig.parameters if k not in {"self", "args", "kwargs"}}


def _extra_params(cls: type, payload: Mapping[str, Any]) -> set[str]:
    return {k for k in _init_params(cls) if k in payload}


def _as_nchw(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 2:
        x = x[None, ...]
    if x.ndim != 3:
        raise ValueError(f"Expected features (N, C, T) or (C, T); got {x.shape}")
    return x


# ======================================================================================
# Rate coding
# ======================================================================================
@register_encoder
class RateEncoder(SpikeEncoder):
    """Amplitude -> firing-rate coding with deterministic error diffusion.

    Each channel drives one neuron; at every step a neuron fires with the
    probability proportional to the normalized amplitude. ``mode="poisson"``
    draws Bernoulli samples; ``mode="deterministic"`` (default) accumulates the
    fractional rate and emits a spike whenever the accumulator crosses 1 —
    reproducible for a fixed seed and noise-free.
    """

    name = "rate"
    description = "Amplitude-to-rate coding (deterministic error diffusion or Poisson)"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 mode: str = "deterministic", gain: float = 1.0) -> None:
        super().__init__(steps=steps, seed=seed)
        if mode not in {"deterministic", "poisson"}:
            raise ValueError("mode must be 'deterministic' or 'poisson'")
        self.mode = mode
        self.gain = float(gain)

    @property
    def num_neurons(self) -> int:
        # Available after fit(); width equals the number of feature channels.
        return int(self.feature_min_.shape[0]) if self.feature_min_ is not None else 0

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        p = np.clip(x * self.gain, 0.0, 1.0)  # (C, T)
        values = _resample(p, self.steps).T  # (steps, C)
        if self.mode == "poisson":
            return (rng.random(values.shape) < values).astype(np.uint8)
        spikes = np.zeros_like(values, dtype=np.uint8)
        acc = np.zeros(values.shape[1], dtype=np.float64)
        for t in range(self.steps):
            acc += values[t]
            fired = np.floor(acc)
            acc -= fired
            spikes[t] = fired.astype(np.uint8)
        return spikes

    def config(self) -> dict[str, Any]:
        return {**super().config(), "mode": self.mode, "gain": self.gain}


# ======================================================================================
# Latency (time-to-first-spike) coding
# ======================================================================================
@register_encoder
class LatencyEncoder(SpikeEncoder):
    """Time-to-first-spike coding on Gaussian tuning curves.

    ``neurons_per_channel`` neurons per channel with receptive fields centred
    evenly on [0, 1]; a neuron fires once, at a latency proportional to how far
    the input falls from its centre. Strong inputs fire early, weak inputs late
    or not at all within the window — the temporal code the SNN exploits.
    """

    name = "latency"
    description = "Time-to-first-spike with Gaussian tuning curves"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 neurons_per_channel: int = 16, sigma: float = 0.2,
                 t_max: float | None = None) -> None:
        super().__init__(steps=steps, seed=seed)
        if neurons_per_channel < 1:
            raise ValueError("neurons_per_channel must be >= 1")
        self.neurons_per_channel = int(neurons_per_channel)
        self.sigma = float(sigma)
        self.t_max = float(t_max) if t_max is not None else float(steps - 1)

    @property
    def num_neurons(self) -> int:
        return int(self.feature_min_.shape[0]) * self.neurons_per_channel if self.feature_min_ is not None else 0

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        values = _resample(x, self.steps)  # (C, steps)
        if self.neurons_per_channel == 1:
            activations = values[:, :, None]
            centres = np.array([0.5], np.float32)
        else:
            centres = np.linspace(0.0, 1.0, self.neurons_per_channel, dtype=np.float32)
            activations = np.exp(
                -0.5 * ((values[:, :, None] - centres[None, None, :]) / max(self.sigma, 1e-6)) ** 2
            )
        activations = activations.transpose(0, 2, 1)  # (C, R, steps)
        spike = np.zeros((self.steps, activations.shape[0] * activations.shape[1]), np.uint8)
        for c in range(activations.shape[0]):
            for r in range(activations.shape[1]):
                trace = activations[c, r]
                peak = trace.max()
                if peak <= 0.0:
                    continue
                # First time the activation is maximal-ish -> latency code
                t_star = int(np.argmax(trace >= peak - 1e-6))
                t = int(round((1.0 - float(trace[t_star])) * self.t_max))
                t = min(max(t, 0), self.steps - 1)
                spike[t, c * self.neurons_per_channel + r] = 1
        return spike

    def config(self) -> dict[str, Any]:
        return {**super().config(), "neurons_per_channel": self.neurons_per_channel,
                "sigma": self.sigma, "t_max": self.t_max}


# ======================================================================================
# Population coding
# ======================================================================================
@register_encoder
class PopulationEncoder(SpikeEncoder):
    """Gaussian receptive-field population with rate-coded outputs."""

    name = "population"
    description = "Gaussian tuning-curve population coding"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 neurons_per_channel: int = 8, sigma: float = 0.15,
                 mode: str = "deterministic") -> None:
        super().__init__(steps=steps, seed=seed)
        self.neurons_per_channel = int(neurons_per_channel)
        self.sigma = float(sigma)
        self.mode = mode

    @property
    def num_neurons(self) -> int:
        return int(self.feature_min_.shape[0]) * self.neurons_per_channel if self.feature_min_ is not None else 0

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        values = _resample(x, self.steps)  # (C, steps)
        centres = np.linspace(0.0, 1.0, self.neurons_per_channel, dtype=np.float32)
        act = np.exp(-0.5 * ((values[:, :, None] - centres[None, None, :]) / max(self.sigma, 1e-6)) ** 2)
        act = act.transpose(0, 2, 1)  # (C, R, steps)
        p = act.reshape(-1, self.steps).T  # (steps, neurons)
        if self.mode == "poisson":
            return (rng.random(p.shape) < p).astype(np.uint8)
        return _error_diffuse(p)

    def config(self) -> dict[str, Any]:
        return {**super().config(), "neurons_per_channel": self.neurons_per_channel,
                "sigma": self.sigma, "mode": self.mode}


# ======================================================================================
# Delta (sigma-delta) coding
# ======================================================================================
@register_encoder
class DeltaEncoder(SpikeEncoder):
    """Sigma-delta modulation: spikes track the signal's *change*.

    A running reconstruction moves one step up or down whenever the error
    exceeds ``threshold``; two neurons per channel encode the sign. Decoding is
    the cumulative sum of the signed spikes.
    """

    name = "delta"
    description = "Sigma-delta error-feedback coding (up/down neurons)"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 threshold: float = 0.1) -> None:
        super().__init__(steps=steps, seed=seed)
        self.threshold = float(threshold)

    @property
    def num_neurons(self) -> int:
        return int(self.feature_min_.shape[0]) * 2 if self.feature_min_ is not None else 0

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        values = _resample(x, self.steps)  # (C, steps)
        c, _ = values.shape
        spikes = np.zeros((self.steps, 2 * c), np.uint8)
        recon = np.zeros(c, np.float64)
        for t in range(self.steps):
            err = values[:, t] - recon
            for j in range(c):
                if err[j] > self.threshold:
                    recon[j] += 1.0
                    spikes[t, 2 * j] = 1          # up neuron
                elif err[j] < -self.threshold:
                    recon[j] -= 1.0
                    spikes[t, 2 * j + 1] = 1      # down neuron
        return spikes

    def config(self) -> dict[str, Any]:
        return {**super().config(), "threshold": self.threshold}



# ======================================================================================
# Onset-event coding with delay classes (event-timing front-end)
# ======================================================================================
@register_encoder
class EventEncoder(SpikeEncoder):
    """Onset events -> delay-class spike trains.

    Audio information lives in *transients*, and a transient has a time. This
    coder detects rising spectral flux per band and emits, for each event, a
    spike on the input neuron that models the event's delay class. Features must
    be ``(channels, frames)`` log-Mel frames; the event list is produced by
    :mod:`neuroaudio._core.encoding.events`.

    The output is binary by construction, which is what makes the first layer
    representable as delayed binary connections on integer-weight hardware.
    """

    name = "event"
    description = "Onset-event timing with delay classes (binary spike trains)"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 delay_classes: int = 2, threshold_scale: float = 1.5,
                 median_window: int = 9, max_events_per_band: int = 3,
                 refractory_frames: int = 2) -> None:
        super().__init__(steps=steps, seed=seed)
        self.delay_classes = int(delay_classes)
        self.threshold_scale = float(threshold_scale)
        self.median_window = int(median_window)
        self.max_events_per_band = int(max_events_per_band)
        self.refractory_frames = int(refractory_frames)

    @property
    def num_neurons(self) -> int:
        bands = int(self.feature_min_.shape[0]) if self.feature_min_ is not None else 0
        return bands * self.delay_classes

    def _config(self) -> "EventConfig":
        from .events import EventConfig

        bands = int(self.feature_min_.shape[0]) if self.feature_min_ is not None else 64
        return EventConfig(
            n_bands=bands,
            steps=self.steps,
            delay_classes=self.delay_classes,
            threshold_scale=self.threshold_scale,
            median_window=self.median_window,
            max_events_per_band=self.max_events_per_band,
            refractory_frames=self.refractory_frames,
        )

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        from .events import detect_events, encode_events

        cfg = self._config()
        frames = np.asarray(x, dtype=np.float32).T  # (channels, frames) -> (frames, bands)
        events = detect_events(frames, cfg)[0]
        return encode_events(events, frames.shape[0], cfg)

    def config(self) -> dict[str, Any]:
        return {
            **super().config(),
            "density_scale": float(getattr(self, "density_scale", 1.0)),
            "delay_classes": self.delay_classes,
            "threshold_scale": self.threshold_scale,
            "median_window": self.median_window,
            "max_events_per_band": self.max_events_per_band,
            "refractory_frames": self.refractory_frames,
        }


# ======================================================================================
# Threshold / step-forward coding
# ======================================================================================
@register_encoder
class ThresholdEncoder(SpikeEncoder):
    """Step-forward threshold crossing: fires on upward crossings of a level."""

    name = "threshold"
    description = "Threshold-crossing (step-forward) coding with refractory period"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 threshold: float = 0.1, refractory: int = 2) -> None:
        super().__init__(steps=steps, seed=seed)
        self.threshold = float(threshold)
        self.refractory = int(refractory)

    @property
    def num_neurons(self) -> int:
        return int(self.feature_min_.shape[0]) if self.feature_min_ is not None else 0

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        values = _resample(x, self.steps)  # (C, steps)
        c, _ = values.shape
        spikes = np.zeros((self.steps, c), np.uint8)
        baseline = values[:, 0].copy()
        last = np.full(c, -10**9, dtype=np.int64)
        for t in range(self.steps):
            crossed = (values[:, t] - baseline) >= self.threshold
            ready = (t - last) > self.refractory
            fire = crossed & ready
            spikes[t, fire] = 1
            baseline[fire] = values[fire, t]
            last[fire] = t
        return spikes

    def config(self) -> dict[str, Any]:
        return {**super().config(), "threshold": self.threshold, "refractory": self.refractory}


# ======================================================================================
# Sensor2Spike adapter
# ======================================================================================
class Sensor2SpikeEncoder(SpikeEncoder):
    """Adapter over the external Sensor2Spike package.

    Sensor2Spike encodes ``(n_samples, n_channels)`` sensor signals and learns
    per-channel ranges in ``fit``. Audio features are frames ``(C, T)``; this
    adapter transposes them to a synthetic ``fs``-sampled multichannel signal
    (one channel per feature band) and sets ``dt_ms`` so the encoder emits
    exactly ``steps`` time bins:

        fs = T / duration,  dt_ms = duration * 1000 / steps

    ``encoder_name`` selects one of Sensor2Spike's coders: ``rate``,
    ``latency``, ``population``, ``delta`` or ``threshold``.
    """

    name = "sensor2spike"
    description = "Adapter for the Sensor2Spike package (rate/latency/population/delta/threshold)"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 encoder_name: str = "rate", duration: float = 5.0,
                 encoder_params: Mapping[str, Any] | None = None) -> None:
        super().__init__(steps=steps, seed=seed)
        try:
            import sensor2spike  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "Sensor2Spike is not installed. Install it with:\n"
                "  pip install git+https://github.com/katepallewarprathmesh-sketch/sensor2spike"
            ) from exc
        self.encoder_name = encoder_name
        self.duration = float(duration)
        self.encoder_params = dict(encoder_params or {})
        self._enc = None

    def fit(self, features: np.ndarray) -> "Sensor2SpikeEncoder":
        from sensor2spike import build_encoder as s2s_build

        x = _as_nchw(features)
        n_frames = x.shape[2]
        fs = n_frames / self.duration
        dt_ms = max(self.duration * 1000.0 / self.steps, 0.1)
        self._fs = float(fs)
        # Frame-based coders (Sensor2Spike's latency coder) require
        # frame_ms >= dt_ms and t_max_ms <= frame_ms; scale them to our bin width
        # unless the caller set them explicitly.
        params = dict(self.encoder_params)
        try:
            sig = __import__("inspect").signature(
                s2s_build(self.encoder_name).__class__.__init__
            )
            accepted = set(sig.parameters)
        except Exception:  # noqa: BLE001 - unknown encoder, let the package complain
            accepted = set()
        if "frame_ms" in accepted:
            params.setdefault("frame_ms", dt_ms)
            params.setdefault("t_max_ms", dt_ms * 0.5)
        # The package fits per-channel ranges on the *training* windows only.
        self._enc = s2s_build(
            self.encoder_name, dt_ms=dt_ms, seed=self.seed, **params
        ).fit(x[0].T, fs=fs)
        for sample in x[1:]:
            self._enc.fit(sample.T, fs=fs)
        self.feature_min_ = x.min(axis=(0, 2))
        self.feature_max_ = x.max(axis=(0, 2))
        self._fitted = True
        return self

    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        assert self._enc is not None
        train = self._enc.transform(x.T, fs=self._fs)  # SpikeTrain
        spikes = np.asarray(train.spikes)  # (n_steps, n_neurons)
        return _resample_steps(spikes, self.steps)

    @property
    def num_neurons(self) -> int:
        return int(self._enc.n_neurons) if self._enc is not None else 0

    def config(self) -> dict[str, Any]:
        return {**super().config(), "encoder_name": self.encoder_name,
                "duration": self.duration, "encoder_params": self.encoder_params}

    def get_state(self) -> dict[str, Any]:
        state = super().get_state()
        state["fs"] = getattr(self, "_fs", None)
        state["sensor2spike"] = None if self._enc is None else self._enc.get_state()
        return state

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "Sensor2SpikeEncoder":
        enc = cls(
            steps=int(state.get("steps", 100)),
            seed=state.get("seed", 0),
            encoder_name=str(state.get("encoder_name", "rate")),
            duration=float(state.get("duration", 5.0)),
            encoder_params=dict(state.get("encoder_params") or {}),
        )
        payload = state.get("sensor2spike")
        if payload:
            from sensor2spike import build_encoder as s2s_build

            # from_state is a classmethod on the concrete encoder class
            concrete = type(s2s_build({"encoder": payload.get("encoder", "rate")}))
            enc._enc = _rehydrate_s2s(concrete.from_state(payload))
            enc._fs = float(state.get("fs") or 0.0)
            fmin, fmax = state.get("feature_min"), state.get("feature_max")
            if fmin is not None:
                enc.feature_min_ = np.asarray(fmin, np.float32)
                enc.feature_max_ = np.asarray(fmax, np.float32)
                enc._fitted = bool(state.get("fitted", True))
        return enc


def _rehydrate_s2s(encoder):
    """Sensor2Spike's ``from_state`` restores ranges but not fitted sub-state
    (e.g. the latency encoder's tuning centres). Re-run the encoder's own
    ``_fit`` on a dummy signal of the right width and restore the ranges."""
    if getattr(encoder, "centers_", 1) is None:  # latency-style encoders
        saved = (encoder.scale_min_, encoder.scale_max_, encoder.n_neurons_)
        encoder.n_neurons_ = None
        encoder._fit(np.zeros((2, int(encoder.n_channels_))))
        if encoder.n_neurons_ is None:
            encoder.n_neurons_ = int(encoder.n_channels_)
        if saved[0] is not None:
            encoder.scale_min_, encoder.scale_max_ = saved[0], saved[1]
            encoder.n_neurons_ = saved[2] if saved[2] is not None else encoder.n_neurons_
    return encoder


# ======================================================================================
# Helpers
# ======================================================================================
def _resample(x: np.ndarray, steps: int) -> np.ndarray:
    """Resample ``(C, T)`` onto ``steps`` bins by linear interpolation."""
    c, t = x.shape
    if t == steps:
        return x.astype(np.float32)
    src = np.linspace(0.0, 1.0, t, dtype=np.float64)
    dst = np.linspace(0.0, 1.0, steps, dtype=np.float64)
    out = np.empty((c, steps), dtype=np.float32)
    for i in range(c):
        out[i] = np.interp(dst, src, x[i]).astype(np.float32)
    return out


def _resample_steps(spikes: np.ndarray, steps: int) -> np.ndarray:
    """Pool a ``(n_steps, neurons)`` spike matrix onto ``steps`` output bins."""
    n, neurons = spikes.shape
    if n == steps:
        return spikes.astype(np.uint8)
    out = np.zeros((steps, neurons), np.uint8)
    # assign each input bin to the nearest output bin; OR-combine collisions
    mapping = np.minimum((np.arange(n) * steps) // max(n, 1), steps - 1)
    for src, dst in enumerate(mapping):
        np.logical_or(out[dst], spikes[src], out=out[dst])
    return out


def _error_diffuse(p: np.ndarray) -> np.ndarray:
    spikes = np.zeros_like(p, dtype=np.uint8)
    acc = np.zeros(p.shape[1], dtype=np.float64)
    for t in range(p.shape[0]):
        acc += p[t]
        fired = np.floor(acc)
        acc -= fired
        spikes[t] = fired.astype(np.uint8)
    return spikes


def spike_statistics(spikes: np.ndarray) -> dict[str, float]:
    """Aggregate metrics over a ``(N, steps, neurons)`` spike tensor."""
    s = np.asarray(spikes)
    total = float(s.sum())
    cells = float(np.prod(s.shape)) if s.size else 1.0
    active = float((s.sum(axis=1) > 0).mean()) if s.size else 0.0
    return {
        "total_spikes": total,
        "mean_spikes_per_sample": total / max(s.shape[0], 1),
        "firing_rate": total / max(cells, 1.0),
        "density": total / max(cells, 1.0),
        "active_fraction": active,
    }



# ======================================================================================
# Multi-channel event coding: onsets + sigma-delta + band power, one spike train
# ======================================================================================
@register_encoder
class MultichannelEventEncoder(SpikeEncoder):
    """Three asynchronous event channels per band, coded together.

    Onset-event coding alone is extremely sparse: a clip yields a few hundred
    spikes, which is close to the integration limit of a dense LIF stack.
    Acoustic information, however, arrives on several *asynchronous* channels:

    * **onset** — rising spectral flux (a transient happened, and when),
    * **delta** — sigma-delta up/down neurons (the band is still moving),
    * **power** — population coding of the band level (how loud, sustained).

    Each channel keeps its own timing and its own input neurons, so the network
    sees transients *and* sustained content in one spike tensor. The result is
    still binary and still delay-codable, but far richer than onsets alone —
    multi-channel event encoding as a neuromorphic audio front-end does it.

    Layout of the output neurons, per band ``b``::

        onset : b * (delay_classes + 2)
        delta : b * (delay_classes + 2) + delay_classes   (+ up/down)
        power : offset_power + b * power_neurons
    """

    name = "multichannel"
    description = "Multi-channel event coding: onsets + sigma-delta + band power"

    def __init__(self, steps: int = 100, seed: int | None = 0,
                 delay_classes: int = 2, threshold_scale: float = 1.5,
                 median_window: int = 9, max_events_per_band: int = 3,
                 refractory_frames: int = 2, delta_threshold: float = 0.1,
                 power_neurons: int = 4, power_sigma: float = 0.25) -> None:
        super().__init__(steps=steps, seed=seed)
        self.delay_classes = int(delay_classes)
        self.threshold_scale = float(threshold_scale)
        self.median_window = int(median_window)
        self.max_events_per_band = int(max_events_per_band)
        self.refractory_frames = int(refractory_frames)
        self.delta_threshold = float(delta_threshold)
        self.power_neurons = int(power_neurons)
        self.power_sigma = float(power_sigma)
        # ``density_scale`` is the adaptive-control hook: it multiplies the
        # error-diffusion thresholds, so an external controller can trade event
        # count against detail without touching the trained weights. 1.0 = the
        # configuration this checkpoint was trained with.
        self.density_scale = 1.0

    # ------------------------------------------------------------------ shape
    @property
    def _bands(self) -> int:
        return int(self.feature_min_.shape[0]) if self.feature_min_ is not None else 0

    @property
    def num_neurons(self) -> int:
        bands = self._bands
        return bands * (self.delay_classes + 2) + bands * self.power_neurons

    # ----------------------------------------------------------------- encode
    def _encode_one(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        from .events import detect_events, encode_events

        bands = x.shape[0]
        frames = np.asarray(x, dtype=np.float32).T          # (frames, bands)
        onset_cfg = self._onset_config(bands)
        events = detect_events(frames, onset_cfg)[0]
        onset = encode_events(events, bands, onset_cfg)      # (steps, bands*delay_classes)
        onset_width = bands * self.delay_classes

        values = _resample(x, self.steps)                    # (bands, steps)
        delta = self._delta_channel(values, bands)           # (steps, bands*2)
        power = self._power_channel(values, bands)           # (steps, bands*power_neurons)
        return np.concatenate([onset, delta, power], axis=1).astype(np.uint8)

    def _onset_config(self, bands: int):
        from .events import EventConfig

        return EventConfig(
            n_bands=bands,
            steps=self.steps,
            delay_classes=self.delay_classes,
            threshold_scale=self.threshold_scale,
            median_window=self.median_window,
            max_events_per_band=self.max_events_per_band,
            refractory_frames=self.refractory_frames,
        )

    def _delta_channel(self, values: np.ndarray, bands: int) -> np.ndarray:
        """Sigma-delta up/down events on the normalised band level."""
        spikes = np.zeros((self.steps, 2 * bands), np.uint8)
        recon = np.zeros(bands, np.float64)
        step = 1.0 / max(self.steps // 4, 1)   # reconstruction step per spike
        # a larger threshold means fewer, larger corrections (fewer events);
        # the reconstruction step follows so the code stays a faithful description
        thresh = self.delta_threshold * max(float(getattr(self, "density_scale", 1.0)), 1e-3)
        step = step * max(float(getattr(self, "density_scale", 1.0)), 1e-3)
        for t in range(self.steps):
            err = values[:, t] - recon
            up = err > thresh
            down = err < -thresh
            spikes[t, 0::2] = up.astype(np.uint8)
            spikes[t, 1::2] = down.astype(np.uint8)
            recon = recon + step * up - step * down
        return spikes

    def _power_channel(self, values: np.ndarray, bands: int) -> np.ndarray:
        """Population coding of the instantaneous band level."""
        centres = np.linspace(0.0, 1.0, self.power_neurons, dtype=np.float32)
        act = np.exp(
            -0.5 * ((values[:, :, None] - centres[None, None, :]) / max(self.power_sigma, 1e-6)) ** 2
        )
        act = act.transpose(0, 2, 1).reshape(-1, self.steps).T   # (steps, bands*R)
        return _error_diffuse(act)

    def config(self) -> dict[str, Any]:
        return {
            **super().config(),
            "density_scale": float(getattr(self, "density_scale", 1.0)),
            "delay_classes": self.delay_classes,
            "threshold_scale": self.threshold_scale,
            "median_window": self.median_window,
            "max_events_per_band": self.max_events_per_band,
            "refractory_frames": self.refractory_frames,
            "delta_threshold": self.delta_threshold,
            "power_neurons": self.power_neurons,
            "power_sigma": self.power_sigma,
        }


# ======================================================================================
# Factory
# ======================================================================================
def build_encoder(config: str | Mapping[str, Any] | SpikeEncoder) -> SpikeEncoder:
    """Build an encoder from a name (``"rate"``) or a config mapping.

    ``{"encoder": "latency", "steps": 100, "neurons_per_channel": 16, ...}``
    """
    if isinstance(config, SpikeEncoder):
        return config
    if isinstance(config, str):
        name, params = config, {}
    elif isinstance(config, Mapping):
        payload = dict(config)
        name = payload.pop("encoder", payload.pop("name", None))
        params = payload
    else:
        raise TypeError(f"Cannot build encoder from {type(config).__name__}")
    if name == "sensor2spike":
        accepted = _init_params(Sensor2SpikeEncoder)
        return Sensor2SpikeEncoder(**{k: v for k, v in params.items() if k in accepted})
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name!r}; available: {sorted(ENCODERS)}")
    cls = ENCODERS[name]
    # Ignore parameters that belong to other encoders (a single config mapping
    # can then be shared across encoders in a comparison sweep).
    accepted = _init_params(cls)
    ignored = sorted(set(params) - accepted)
    kwargs = {k: v for k, v in params.items() if k in accepted}
    enc = cls(**kwargs)
    if ignored:
        enc.ignored_params = ignored  # type: ignore[attr-defined]
    return enc


def encoder_from_state(state: Mapping[str, Any]) -> SpikeEncoder:
    name = state["encoder"]
    if name == "sensor2spike":
        return Sensor2SpikeEncoder.from_state(state)
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name!r}")
    cls = ENCODERS[name]
    payload = dict(state)
    payload.pop("encoder", None)
    payload.pop("feature_min", None)
    payload.pop("feature_max", None)
    payload.pop("fitted", None)
    kwargs = {k: v for k, v in payload.items() if k in _init_params(cls)}
    enc = cls(**kwargs)
    if state.get("feature_min") is not None:
        enc.feature_min_ = np.asarray(state["feature_min"], np.float32)
        enc.feature_max_ = np.asarray(state["feature_max"], np.float32)
        enc._fitted = bool(state.get("fitted", True))
    return enc
