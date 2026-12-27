from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.temporal_events import extract_alerts, score_policy
from minesafe.replay.event_fixture import build_rule_input, load_event_config


ROOT = Path(__file__).parents[2]
CONFIG = ROOT / "configs" / "evaluation" / "temporal_regression.yaml"


def test_n2_has_exact_alert_intervals_and_operational_counts() -> None:
    config = load_event_config(CONFIG)
    states = build_rule_input(config)
    result = score_policy(states, config.references, 2, config.fps, config.temporal_iou_threshold)

    assert [(alert.start_frame, alert.end_frame) for alert in result.alerts] == [(11, 18), (33, 34)]
    assert [alert.confirmation_frame for alert in result.alerts] == [11, 33]
    assert (len(result.matches), len(result.false_positive_alert_ids), len(result.missed_reference_ids)) == (2, 0, 0)
    assert result.observable_frames == 55


def test_not_observed_resets_partial_confirmation_without_physical_exit() -> None:
    alerts, indications, timeline = extract_alerts(
        [ZoneState.INSIDE, ZoneState.NOT_OBSERVED, ZoneState.INSIDE, ZoneState.OUTSIDE],
        confirmation_frames=2,
    )

    assert alerts == []
    assert [(item.first_indication_frame, item.end_frame, item.interrupted_by) for item in indications] == [
        (0, 1, "not_observed"),
        (2, 3, "outside"),
    ]
    assert not timeline[1].alert_active


def test_zero_confirmation_threshold_is_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="confirmation_frames must be positive"):
        extract_alerts([ZoneState.INSIDE], confirmation_frames=0)


def _run_event(output_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "evaluation" / "run_event_benchmark.py"),
        "--headless",
        "--config",
        str(CONFIG),
        "--output-dir",
        str(output_dir),
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, f"Event headless replay failed:\n{result.stdout}\n{result.stderr}"
    with (output_dir / "event_events.csv").open("r", encoding="utf-8", newline="") as handle:
        events = [row for row in csv.DictReader(handle) if row["policy_n"] == "2"]
    with (output_dir / "event_state_stream.csv").open("r", encoding="utf-8", newline="") as handle:
        states = list(csv.DictReader(handle))
    return events, states


def test_event_n2_headless_cli_reports_expected_events_and_replay_is_deterministic(tmp_path: Path) -> None:
    first_events, first_states = _run_event(tmp_path / "replay-a")
    repeat_events, repeat_states = _run_event(tmp_path / "replay-b")

    matched = [row for row in first_events if row["row_type"] == "ALERT_MATCH"]
    intervals = [(int(row["start_frame"]), int(row["end_frame_exclusive"])) for row in matched]
    assert intervals == [(11, 18), (33, 34)], (
        "N=2 expected alert intervals [11,18) and [33,34); "
        f"observed {intervals} with rows {matched}"
    )
    assert [int(row["confirmation_frame"]) for row in matched] == [11, 33]
    assert {int(row["tp"]) for row in first_events} == {2}
    assert {int(row["fp"]) for row in first_events} == {0}
    assert {int(row["fn"]) for row in first_events} == {0}
    assert {int(row["observable_frames"]) for row in first_events} == {55}
    assert first_events == repeat_events
    assert first_states == repeat_states

