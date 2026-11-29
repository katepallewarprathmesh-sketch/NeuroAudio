"""Adaptive event-budget intelligence: controllers and the pipeline contract."""

from __future__ import annotations

import numpy as np
import pytest

from neuroaudio.adaptive import (
    AdaptivePipeline,
    AdaptiveSenseConfig,
    BudgetManager,
    ConfidenceMonitor,
    EventController,
)


# --------------------------------------------------------------- controllers
def test_novelty_is_zero_for_a_steady_signal_and_high_for_a_changing_one():
    steady = np.ones((8, 32), dtype=np.float32)
    rng = np.random.default_rng(0)
    changing = rng.random((8, 32)).astype(np.float32)
    ctrl = EventController()
    assert ctrl.novelty(steady) == pytest.approx(0.0, abs=1e-6)
    assert ctrl.novelty(changing) > ctrl.novelty(steady)


def test_threshold_falls_for_repetitive_audio():
    """A steady input is cheap to encode: the threshold rises, so fewer events fire."""
    cfg = AdaptiveSenseConfig(target_activity=0.2, threshold_gain=1.5, smoothing=1.0)
    ctrl = EventController(cfg)
    for _ in range(3):
        ctrl.observe(np.ones((8, 32), dtype=np.float32) * 0.5)   # a held tone
    assert ctrl.threshold_scale < 1.0
    assert ctrl.reason() == "stable"


def test_threshold_rises_for_rich_audio():
    """Busy or novel audio earns detail: the threshold drops, more events fire."""
    cfg = AdaptiveSenseConfig(target_activity=0.2, threshold_gain=1.5, smoothing=1.0)
    ctrl = EventController(cfg)
    rng = np.random.default_rng(1)
    for _ in range(3):
        ctrl.observe(rng.random((8, 32)).astype(np.float32))
    assert ctrl.threshold_scale > 1.0
    assert ctrl.reason() == "changing"


def test_density_feedback_moves_the_operating_point():
    """Once the encoder reports its realised density, the scale follows it."""
    cfg = AdaptiveSenseConfig(target_activity=0.2, threshold_gain=1.5, smoothing=1.0)
    busy, idle = EventController(cfg), EventController(cfg)
    patch = np.random.default_rng(3).random((8, 32)).astype(np.float32)
    busy.report_density(0.8)          # the encoder is emitting a lot
    idle.report_density(0.02)         # almost nothing fires
    busy.observe(patch)
    idle.observe(patch)
    assert busy.density > idle.density
    # a busy encoder raises the threshold (fewer events), an idle one lowers it
    assert busy.threshold_scale > idle.threshold_scale


def test_budget_spends_more_on_ambiguity_and_less_on_confidence():
    cfg = AdaptiveSenseConfig(budget_steps=(40, 100), confidence_floor=0.35,
                              confidence_ceiling=0.70, patience=1)
    b = BudgetManager(cfg)
    assert b.plan(0.2, confidence=0.10) == 100          # ambiguous: buy detail
    assert b.plan(0.2, confidence=0.95) == 40           # confident: spend the floor
    assert 40 <= b.plan(0.2, confidence=0.5) <= 100      # middle of the budget
    assert 0.0 < b.saved_fraction < 1.0


def test_budget_rejects_an_impossible_range():
    with pytest.raises(ValueError):
        BudgetManager(AdaptiveSenseConfig(budget_steps=(90, 50)))


def test_confidence_monitor_penalises_flickering_decisions():
    m = ConfidenceMonitor(window=4)
    for i in range(4):
        m.update(np.array([0.6, 0.2, 0.1, 0.1]), 0)
    stable = m.confidence
    m.reset()
    for i, pred in enumerate([0, 1, 0, 1]):
        m.update(np.array([0.6, 0.2, 0.1, 0.1]), pred)
    assert m.confidence < stable
    assert not m.stable


def test_gate_opens_for_changing_audio_and_closes_when_steady_and_confident():
    cfg = AdaptiveSenseConfig(gate_novelty=0.05)
    ctrl = EventController(cfg)
    rng = np.random.default_rng(2)
    ctrl.observe(rng.random((8, 32)).astype(np.float32))
    assert ctrl.should_process(confidence=0.9, last_label="dog")[0] is True

    steady = EventController(cfg)
    for _ in range(3):
        steady.observe(np.ones((8, 32), dtype=np.float32))
    # a steady window is skipped only once the previous decision is confident
    assert steady.should_process(confidence=0.9, last_label="dog")[0] is False
    assert steady.should_process(confidence=0.1, last_label="dog")[0] is True
    # and never before any decision exists
    assert steady.should_process(None, None)[0] is True


# ------------------------------------------------------------------ pipeline
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import torch

    from neuroaudio._core.encoding.encoders import build_encoder
    from neuroaudio._core.models.snn import SNNConfig, SNNModel

    torch.manual_seed(0)
    features = torch.rand(12, 8, 40).numpy().astype(np.float32)
    labels = np.arange(12) % 4
    enc = build_encoder({"encoder": "population", "steps": 40, "neurons_per_channel": 4})
    enc.fit(features)
    spikes = enc.encode(features).astype(np.float32)
    model = SNNModel(SNNConfig(input_dim=spikes.shape[2], num_classes=4, hidden=(16, 8),
                               time_slices=1, backend="native"))
    model.calibrate_activity(torch.from_numpy(spikes[:6]))
    model.eval()

    class _Stub:
        pass

    clf = _Stub()
    clf.model = model
    clf.encoder = enc
    clf.classes = ("a", "b", "c", "d")
    clf.feature_config = {"kind": "logmel", "n_mels": 8}
    clf.preprocess_config = {"sample_rate": 22050, "duration": 5.0}
    return clf, features


def test_pipeline_reports_events_and_a_decision(trained):
    clf, features = trained
    pipe = AdaptivePipeline(clf, AdaptiveSenseConfig(budget_steps=(20, 40)))
    window = pipe.predict_features(features[0])
    assert window.label in clf.classes
    assert 0.0 <= window.confidence <= 1.0
    assert 20 <= window.decision.steps <= 40
    assert window.synaptic_events > 0
    assert 0.0 <= window.savings_vs_dense < 1.0
    assert set(window.as_dict()) >= {"label", "confidence", "decision", "synaptic_events"}


def test_pipeline_is_deterministic(trained):
    clf, features = trained
    cfg = AdaptiveSenseConfig(budget_steps=(20, 40))
    a = AdaptivePipeline(clf, cfg).predict_features(features[1])
    b = AdaptivePipeline(clf, cfg).predict_features(features[1])
    assert a.label == b.label
    assert a.synaptic_events == b.synaptic_events


def test_fixed_case_matches_the_full_budget(trained):
    clf, features = trained
    cfg = AdaptiveSenseConfig(budget_steps=(20, 40))
    pipe = AdaptivePipeline(clf, cfg)
    fixed = pipe.fixed_case(features[2])
    assert fixed["steps"] == 40
    assert fixed["synaptic_events"] > 0


def test_budget_control_never_exceeds_its_ceiling(trained):
    clf, features = trained
    cfg = AdaptiveSenseConfig(budget_steps=(20, 30))
    pipe = AdaptivePipeline(clf, cfg)
    for i in range(6):
        w = pipe.predict_features(features[i])
        assert w.decision.steps <= 30


def test_calibration_picks_the_cheapest_point_within_tolerance(tmp_path):
    import json

    from neuroaudio.adaptive import calibrate_from_sweeps

    budget = {"sweep": [
        {"steps": 100, "accuracy": 0.370, "synaptic_events_per_clip": 5800000},
        {"steps": 85, "accuracy": 0.3775, "synaptic_events_per_clip": 4900000},
        {"steps": 40, "accuracy": 0.300, "synaptic_events_per_clip": 2300000},
    ]}
    density = {"sweep": [
        {"density_scale": 1.0, "accuracy": 0.370, "input_spikes_per_clip": 13400},
        {"density_scale": 1.1, "accuracy": 0.3775, "input_spikes_per_clip": 13200},
        {"density_scale": 1.5, "accuracy": 0.330, "input_spikes_per_clip": 12700},
    ]}
    b = tmp_path / "budget.json"
    d = tmp_path / "density.json"
    b.write_text(json.dumps(budget))
    d.write_text(json.dumps(density))
    cfg = calibrate_from_sweeps(b, d, tolerance=0.01)
    # 85 steps is more accurate and cheaper; 40 steps is 7 points worse and excluded
    assert cfg.budget_steps[1] == 85
    assert cfg.budget_steps[0] < cfg.budget_steps[1]
    assert cfg.target_activity > 0


def test_calibration_refuses_to_guess(tmp_path):
    import pytest

    from neuroaudio.adaptive import calibrate_from_sweeps

    with pytest.raises(FileNotFoundError):
        calibrate_from_sweeps(tmp_path / "missing.json", tmp_path / "missing2.json")
