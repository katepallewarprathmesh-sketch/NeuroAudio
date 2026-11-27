"""NeuroAudio: event-driven audio classification (ANN vs SNN) on ESC-50.

Public API (spec §6)::

    import neuroaudio as na

    model = na.AudioClassifier(architecture="snn", encoder="latency")
    model.train(dataset="esc50", data_root="data/esc50", epochs=50)
    print(model.evaluate().accuracy)

Internal implementation lives under ``neuroaudio._core``.
"""

from __future__ import annotations

from .api import (
    ANNConfig,
    AudioClassifier,
    Dataset,
    DatasetRegistry,
    ESC50,
    EvalResult,
    Prediction,
    PreprocessConfig,
    SNNConfig,
    TrainConfig,
    build_encoder,
    compare_markdown,
    export_results,
    list_encoders,
    list_transforms,
    stream_file,
)
from ._core.encoding.encoders import ENCODERS, encoder_from_state, spike_statistics

__version__ = "0.2.0"

__all__ = [
    "AudioClassifier",
    "EvalResult",
    "Prediction",
    "Dataset",
    "DatasetRegistry",
    "ESC50",
    "PreprocessConfig",
    "TrainConfig",
    "ANNConfig",
    "SNNConfig",
    "build_encoder",
    "list_encoders",
    "list_transforms",
    "encoder_from_state",
    "spike_statistics",
    "stream_file",
    "export_results",
    "compare_markdown",
    "ENCODERS",
    "__version__",
]
