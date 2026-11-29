"""Adaptive event-budget intelligence: the product's signature layer.

    from neuroaudio.adaptive import AdaptiveSenseConfig, EventController, BudgetManager

    controller = EventController(AdaptiveSenseConfig())
    budget = BudgetManager(controller.cfg)
    novelty = controller.observe(features)          # how much the input changed
    steps = budget.plan(novelty, confidence=None)   # how much compute to spend

The same objects drive the streaming loop, the CLI benchmark and the dashboard,
so what the demo shows is what the measurement reports.
"""

from .controller import (
    AdaptiveDecision,
    calibrate_from_sweeps,
    AdaptiveSenseConfig,
    BudgetManager,
    ConfidenceMonitor,
    EventController,
    frame_activity,
)
from .pipeline import AdaptivePipeline, AdaptiveWindow  # noqa: F401

__all__ = [
    "AdaptiveDecision",
    "AdaptiveSenseConfig",
    "AdaptivePipeline",
    "AdaptiveWindow",
    "BudgetManager",
    "calibrate_from_sweeps",
    "ConfidenceMonitor",
    "EventController",
    "frame_activity",
]
