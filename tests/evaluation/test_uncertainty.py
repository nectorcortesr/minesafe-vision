from __future__ import annotations

from pathlib import Path

import pytest

from minesafe.evaluation.uncertainty_metrics import evaluate_scenario
from minesafe.evaluation.zone_states import ZoneState, classify_band, classify_binary
from minesafe.replay.noisy_position_source import UncertaintyScenario, load_uncertainty_config


def test_band_touching_boundary_from_inside_is_inside() -> None:
    state, lower, upper = classify_band(-0.196, 0.10)
    assert state == ZoneState.INSIDE
    assert lower == pytest.approx(-0.392)
    assert upper == pytest.approx(0.0, abs=1e-12)


def test_band_touching_boundary_from_outside_is_uncertain() -> None:
    state, lower, upper = classify_band(0.196, 0.10)
    assert state == ZoneState.UNCERTAIN
    assert lower == pytest.approx(0.0, abs=1e-12)
    assert upper == pytest.approx(0.392)


def test_band_crossing_boundary_is_uncertain() -> None:
    state, lower, upper = classify_band(-0.04, 0.10)
    assert state == ZoneState.UNCERTAIN
    assert lower == pytest.approx(-0.236)
    assert upper == pytest.approx(0.156)


def test_band_completely_outside_is_outside() -> None:
    state, lower, upper = classify_band(0.35, 0.10)
    assert state == ZoneState.OUTSIDE
    assert lower == pytest.approx(0.154)
    assert upper == pytest.approx(0.546)


def test_missing_measurement_is_not_observed_for_both_rules() -> None:
    assert classify_binary(None) == ZoneState.NOT_OBSERVED
    state, lower, upper = classify_band(None, 0.10)
    assert state == ZoneState.NOT_OBSERVED
    assert lower is None and upper is None


def test_reference_metrics_match_seeded_scenarios() -> None:
    config = load_uncertainty_config(Path(__file__).parents[2] / "configs" / "evaluation" / "uncertainty_replay.yaml")
    expected = {
        "near": (68, 1, 52, 385),
        "far": (0, 0, 373, 380),
        "biased": (376, 126, 126, 124),
    }
    for name, result in expected.items():
        run = evaluate_scenario(config.scenarios[name], config)
        metrics = run.metrics
        assert (
            metrics.binary_false_inside,
            metrics.band_false_inside,
            metrics.firm_decisions,
            metrics.band_coverage_count,
        ) == result


def test_narrower_band_increases_firm_decisions_but_reduces_coverage() -> None:
    config = load_uncertainty_config(Path(__file__).parents[2] / "configs" / "evaluation" / "uncertainty_replay.yaml")
    default = evaluate_scenario(config.scenarios["near"], config, sigma_band_m=0.10)
    narrow = evaluate_scenario(config.scenarios["near"], config, sigma_band_m=0.05)
    assert (narrow.metrics.firm_decisions, narrow.metrics.band_coverage_count) == (192, 281)
    assert narrow.metrics.firm_decisions > default.metrics.firm_decisions
    assert narrow.metrics.band_coverage_count < default.metrics.band_coverage_count


def test_missing_frame_is_not_observed_and_preserves_timestamp() -> None:
    scenario = UncertaintyScenario("test", 0.10, 0.0, 7)
    config = load_uncertainty_config(Path(__file__).parents[2] / "configs" / "evaluation" / "uncertainty_replay.yaml")
    run = evaluate_scenario(scenario, config, missing_frame=25)
    row = run.frames[25]
    assert row.measurement.x_observed_m is None
    assert row.measurement.timestamp_s == pytest.approx(1.25)
    assert row.binary_state == ZoneState.NOT_OBSERVED
    assert row.band_state == ZoneState.NOT_OBSERVED
