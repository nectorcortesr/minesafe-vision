from __future__ import annotations

from pathlib import Path

import pytest

from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.temporal_events import AlertEvent, evaluate_all_policies, extract_alerts, match_events, temporal_iou
from minesafe.replay.event_fixture import ReferenceEvent, build_reference_states, build_rule_input, load_event_config


def _config():
    return load_event_config(Path(__file__).parents[2] / "configs" / "evaluation" / "event_benchmark.yaml")


def test_reference_and_rule_input_are_separate_streams() -> None:
    config = _config()
    reference = build_reference_states(config)
    inputs = build_rule_input(config)
    assert reference[4] == ZoneState.OUTSIDE
    assert inputs[4] == ZoneState.INSIDE
    assert reference[42] == inputs[42] == ZoneState.NOT_OBSERVED
    assert sum(state != ZoneState.NOT_OBSERVED for state in inputs) == 55


def test_event_metrics_match_n1_n2_n3_acceptance() -> None:
    config = _config()
    results = evaluate_all_policies(config, build_rule_input(config))
    assert (len(results[1].matches), len(results[1].false_positive_alert_ids), len(results[1].missed_reference_ids)) == (2, 2, 0)
    assert (len(results[2].matches), len(results[2].false_positive_alert_ids), len(results[2].missed_reference_ids)) == (2, 0, 0)
    assert (len(results[3].matches), len(results[3].false_positive_alert_ids), len(results[3].missed_reference_ids)) == (1, 0, 1)
    assert (results[1].precision, results[1].recall) == (0.5, 1.0)
    assert (results[2].precision, results[2].recall) == (1.0, 1.0)
    assert (results[3].precision, results[3].recall) == (1.0, 0.5)
    assert results[2].delays_s == pytest.approx((0.05, 0.05))
    assert results[3].delays_s == pytest.approx((0.10,))
    brief = next(alert for alert in results[2].alerts if alert.first_indication_frame == 32)
    assert (brief.confirmation_frame, brief.start_frame, brief.end_frame) == (33, 33, 34)
    assert next(interval for interval in results[3].indications if interval.first_indication_frame == 32).confirmation_frame is None


def test_temporal_iou_exact_threshold_is_inclusive() -> None:
    assert temporal_iou((12, 18), (10, 18)) == pytest.approx(0.75)
    alert = AlertEvent("A001", 32, 33, 33, 34, False, "outside")
    reference = ReferenceEvent("brief", 32, 34)
    assert temporal_iou((alert.start_frame, alert.end_frame), (reference.start_frame, reference.end_frame)) == pytest.approx(0.50)
    assert match_events([alert], [reference], 0.50)[0].reference_id == "brief"


def test_event_matching_is_one_to_one_and_prioritizes_larger_iou() -> None:
    alerts = [
        AlertEvent("A002", 11, 11, 11, 18, False, "outside"),
        AlertEvent("A001", 10, 10, 10, 18, False, "outside"),
    ]
    references = [ReferenceEvent("crossing", 10, 18)]
    matches = match_events(alerts, references, 0.50)
    assert len(matches) == 1
    assert matches[0].alert_id == "A001"
    assert matches[0].iou == pytest.approx(1.0)


def test_not_observed_interrupts_active_alert_without_physical_exit() -> None:
    alerts, indications, timeline = extract_alerts(
        [ZoneState.INSIDE, ZoneState.INSIDE, ZoneState.NOT_OBSERVED, ZoneState.OUTSIDE],
        confirmation_frames=2,
    )
    assert len(alerts) == 1
    assert (alerts[0].start_frame, alerts[0].end_frame) == (1, 2)
    assert alerts[0].interrupted is True
    assert alerts[0].close_reason == "not_observed"
    assert timeline[2].alert_active is False
    assert indications[0].interrupted_by == "not_observed"


def test_uncertain_breaks_consecutive_confirmation_count() -> None:
    alerts, indications, _ = extract_alerts(
        [ZoneState.INSIDE, ZoneState.UNCERTAIN, ZoneState.INSIDE, ZoneState.OUTSIDE],
        confirmation_frames=2,
    )
    assert alerts == []
    assert [item.first_indication_frame for item in indications] == [0, 2]
    assert all(item.confirmation_frame is None for item in indications)
