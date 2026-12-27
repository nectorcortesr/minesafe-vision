"""Configuration reproducible configuration replay and validated live reload."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import yaml

from minesafe.evaluation.event_benchmark import main as event_replay_main
from minesafe.replay.event_fixture import EventReplayFixture, load_event_config
from minesafe.replay.configuration_session import ReplayConfigurationSession, load_replay_settings
from minesafe.visualization.configuration_replay import ConfigurationReplayViewer, show_live_session


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "replay" / "configuration_replay.yaml"
DEFAULT_EVENT_CONFIG = PROJECT_ROOT / "configs" / "evaluation" / "event_benchmark.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "replay" / "configuration"


def _resolve_event_path(config_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    settings = load_replay_settings(config_path)
    candidate = Path(settings.source_config)
    if candidate.is_absolute():
        return candidate
    relative = config_path.parent / candidate
    return relative if relative.exists() else PROJECT_ROOT / "configs" / candidate


def _write_effective_event_config(source_path: Path, target_path: Path, confirmation_frames: int) -> None:
    with source_path.open("r", encoding="utf-8") as handle:
        document: dict[str, Any] = yaml.safe_load(handle) or {}
    document.setdefault("events", {})["confirmation_frames"] = [confirmation_frames]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False, allow_unicode=True)


def _read_run_events(
    run_dir: Path,
    confirmation_frames: int,
    fps: int,
    time_base_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with (run_dir / "event_events.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["policy_n"]) == confirmation_frames]
    alert_rows = [row for row in rows if row["row_type"] in {"ALERT_MATCH", "ALERT_FALSE_POSITIVE"}]
    missed_rows = [row for row in rows if row["row_type"] == "MISSED_REFERENCE"]
    if not rows:
        raise RuntimeError(f"Event replay did not export rows for N={confirmation_frames}: {run_dir}")
    summary = rows[0]
    events = [
        {
            "row_type": row["row_type"],
            "alert_id": row["alert_id"],
            "reference_id": row["reference_id"],
            "first_indication_frame": int(row["first_indication_frame"]),
            "confirmation_frame": int(row["confirmation_frame"]),
            "start_frame": int(row["start_frame"]),
            "end_frame_exclusive": int(row["end_frame_exclusive"]),
            "confirmation_time_s": time_base_s + float(row["confirmation_frame"]) / fps,
            "confirmation_delay_s": float(row["confirmation_delay_s"]) if row["confirmation_delay_s"] else None,
            "temporal_iou": float(row["temporal_iou"]) if row["temporal_iou"] else None,
        }
        for row in alert_rows
    ]
    missed = [row["reference_id"] for row in missed_rows]
    matched = [event for event in events if event["row_type"] == "ALERT_MATCH"]
    return events, {
        "tp": int(summary["tp"]),
        "fp": int(summary["fp"]),
        "fn": int(summary["fn"]),
        "precision": float(summary["precision"]),
        "recall": float(summary["recall"]),
        "observable_frames": int(summary["observable_frames"]),
        "observable_coverage": float(summary["observable_coverage"]),
        "matched_events": matched,
        "missed_reference_ids": missed,
    }


def _execute_saved_run(
    source_event_config: Path,
    run_root: Path,
    run_number: int,
    label: str,
    confirmation_frames: int,
    clip_id: str,
    fps: int,
    frames: int,
    time_base_s: float,
) -> dict[str, Any]:
    run_id = f"{run_number:02d}_{label}_n{confirmation_frames}"
    run_dir = run_root / run_id
    effective_config_path = run_dir / "effective_event_config.yaml"
    _write_effective_event_config(source_event_config, effective_config_path, confirmation_frames)
    output_dir = run_dir / "replay_output"
    # Exercise the existing Event command-line replay entry point with the exact
    # saved config snapshot, so this run can be reproduced independently.
    status = event_replay_main(
        ["--headless", "--config", str(effective_config_path), "--output-dir", str(output_dir)]
    )
    if status != 0:
        raise RuntimeError(f"Event replay entry point failed for {run_id} with status {status}")
    events, metrics = _read_run_events(output_dir, confirmation_frames, fps, time_base_s)
    effective = {
        "clip_id": clip_id,
        "source_config_path": str(source_event_config),
        "confirmation_frames": confirmation_frames,
        "fps": fps,
        "frames": frames,
        "time_base_s": time_base_s,
    }
    manifest = {
        "run_id": run_id,
        "label": label,
        "clip_id": clip_id,
        "temporal_base": {
            "first_frame": 0,
            "time_base_s": time_base_s,
            "fps": fps,
            "timestamp_expression": "time_base_s + frame / fps",
        },
        "effective_configuration": effective,
        "effective_config_file": str(effective_config_path.relative_to(run_dir)),
        "replay_entry_point": "scripts/evaluation/run_event_benchmark.py --headless --config <effective_event_config.yaml>",
        "outputs": {
            "event_csv": "replay_output/event_events.csv",
            "state_csv": "replay_output/event_state_stream.csv",
            "timeline_png": "replay_output/event_timeline.png",
        },
        "metrics": {key: value for key, value in metrics.items() if key not in {"matched_events", "missed_reference_ids"}},
        "events": events,
        "missed_reference_ids": metrics["missed_reference_ids"],
    }
    with (run_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    record = {
        "run_id": run_id,
        "label": label,
        "confirmation_frames": confirmation_frames,
        "effective_config_path": str(effective_config_path.relative_to(run_root.parent)),
        "run_dir": str(run_dir),
        "events": events,
        **metrics,
    }
    return record


def _write_run_csvs(output_dir: Path, records: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_fields = ["run_id", "label", "confirmation_frames", "tp", "fp", "fn", "precision", "recall", "observable_frames", "observable_coverage", "confirmation_frames_csv", "confirmation_times_s"]
    with (output_dir / "configuration_run_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields)
        writer.writeheader()
        for record in records:
            matches = record["matched_events"]
            writer.writerow(
                {
                    "run_id": record["run_id"],
                    "label": record["label"],
                    "confirmation_frames": record["confirmation_frames"],
                    "tp": record["tp"], "fp": record["fp"], "fn": record["fn"],
                    "precision": f"{record['precision']:.6f}", "recall": f"{record['recall']:.6f}",
                    "observable_frames": record["observable_frames"],
                    "observable_coverage": f"{record['observable_coverage']:.6f}",
                    "confirmation_frames_csv": ";".join(str(event["confirmation_frame"]) for event in matches),
                    "confirmation_times_s": ";".join(f"{event['confirmation_time_s']:.3f}" for event in matches),
                }
            )
    event_fields = [
        "run_id", "label", "confirmation_frames", "row_type", "alert_id", "reference_id",
        "first_indication_frame", "confirmation_frame", "confirmation_time_s", "start_frame", "end_frame_exclusive",
        "confirmation_delay_s", "temporal_iou",
    ]
    with (output_dir / "configuration_event_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=event_fields)
        writer.writeheader()
        for record in records:
            for event in record["events"]:
                writer.writerow({"run_id": record["run_id"], "label": record["label"], "confirmation_frames": record["confirmation_frames"], **event})


def _test_invalid_n0(config_path: Path, event_config_path: Path, output_dir: Path) -> dict[str, Any]:
    settings = load_replay_settings(config_path)
    source_config = load_event_config(event_config_path)
    invalid_path = output_dir / "configuration_invalid_n0.yaml"
    with invalid_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "replay": {
                    "clip_id": settings.clip_id,
                    "source_config": settings.source_config,
                    "frames": settings.frames,
                    "fps": settings.fps,
                    "time_base_s": settings.time_base_s,
                },
                "rule": {"confirmation_frames": 0},
            },
            handle,
            sort_keys=False,
        )
    session = ReplayConfigurationSession(settings, source_config, invalid_path)
    session.set_frame(17)
    valid = session.reload_from_file(invalid_path)
    result = {
        "candidate_confirmation_frames": 0,
        "accepted": valid,
        "active_n_after": session.active_n,
        "frame_after": session.frame_index,
        "error": session.last_error,
        "candidate_config_path": str(invalid_path),
    }
    if valid or session.active_n != 2 or session.frame_index != 17 or not session.last_error:
        raise AssertionError(f"Invalid N=0 reload changed the active replay: {result}")
    return result


def _validate_sequence(records: list[dict[str, Any]]) -> bool:
    if len(records) != 3:
        raise ValueError("Configuration A/B/A sequence needs three saved runs")
    first_a, run_b, repeated_a = records
    confirms_a = [event["confirmation_frame"] for event in first_a["matched_events"]]
    confirms_b = [event["confirmation_frame"] for event in run_b["matched_events"]]
    confirms_repeat = [event["confirmation_frame"] for event in repeated_a["matched_events"]]
    if first_a["confirmation_frames"] != 2 or confirms_a != [11, 33]:
        raise AssertionError(f"Configuration initial N=2 run did not confirm at frames 11 and 33: {confirms_a}")
    if run_b["confirmation_frames"] != 3 or confirms_b != [12]:
        raise AssertionError(f"Configuration N=3 run did not retain only frame 12: {confirms_b}")
    signature = lambda record: [
        (event["reference_id"], event["first_indication_frame"], event["confirmation_frame"], event["confirmation_time_s"])
        for event in record["matched_events"]
    ]
    if signature(first_a) != signature(repeated_a):
        raise AssertionError("Repeated N=2 run changed event frames or video times")
    first_state_stream = Path(first_a["run_dir"]) / "replay_output" / "event_state_stream.csv"
    repeated_state_stream = Path(repeated_a["run_dir"]) / "replay_output" / "event_state_stream.csv"
    if first_state_stream.read_bytes() != repeated_state_stream.read_bytes():
        raise AssertionError("Repeated N=2 run changed the frame-by-frame state stream")
    return True


def run_headless(config_path: Path, event_config_path: Path, output_dir: Path, manual_n: int | None = None) -> int:
    settings = load_replay_settings(config_path)
    event_config = load_event_config(event_config_path)
    if (settings.frames, settings.fps) != (event_config.frames, event_config.fps):
        raise ValueError("Configuration and Event configs must use the same frame count and frame rate")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_root = output_dir / "configuration_runs"
    if manual_n is None:
        plan = [("A", 2), ("B", 3), ("A_repeat", 2)]
    else:
        if type(manual_n) is not int or manual_n <= 0:
            raise ValueError("--manual-n must be a positive integer")
        plan = [(f"manual_n{manual_n}", manual_n)]
    records = [
        _execute_saved_run(
            event_config_path,
            run_root,
            index,
            label,
            n,
            settings.clip_id,
            settings.fps,
            settings.frames,
            settings.time_base_s,
        )
        for index, (label, n) in enumerate(plan, start=1)
    ]
    equivalent = _validate_sequence(records) if manual_n is None else None
    invalid_reload = _test_invalid_n0(config_path, event_config_path, output_dir) if manual_n is None else None
    _write_run_csvs(output_dir, records)
    if manual_n is None:
        with (output_dir / "configuration_invalid_reload.json").open("w", encoding="utf-8") as handle:
            json.dump(invalid_reload, handle, indent=2)
        validation = {
            "sequence_passed": equivalent,
            "initial_n2_confirmation_frames": [event["confirmation_frame"] for event in records[0]["matched_events"]],
            "initial_n2_confirmation_times_s": [event["confirmation_time_s"] for event in records[0]["matched_events"]],
            "n3_confirmation_frames": [event["confirmation_frame"] for event in records[1]["matched_events"]],
            "repeat_n2_confirmation_frames": [event["confirmation_frame"] for event in records[2]["matched_events"]],
            "repeat_n2_confirmation_times_s": [event["confirmation_time_s"] for event in records[2]["matched_events"]],
            "n0_reload_rejected_without_mutation": not invalid_reload["accepted"] and invalid_reload["active_n_after"] == 2 and invalid_reload["frame_after"] == 17,
        }
        with (output_dir / "configuration_validation.json").open("w", encoding="utf-8") as handle:
            json.dump(validation, handle, indent=2)
        image = ConfigurationReplayViewer().render(event_config, records, invalid_reload)
        if not cv2.imwrite(str(output_dir / "configuration_comparison.png"), image):
            raise RuntimeError("Could not write Configuration comparison PNG")
        print("Configuration A/B/A: N=2 confirms frames 11 and 33; N=3 confirms frame 12; repeated N=2 has matching frame/time signatures")
        print("N=0 reload: rejected; active N=2 and frame 17 retained")
    else:
        print(f"Manual N={manual_n}: confirmations at frames {[event['confirmation_frame'] for event in records[0]['matched_events']]}; false alerts at frames {[event['confirmation_frame'] for event in records[0]['events'] if event['row_type']=='ALERT_FALSE_POSITIVE']}")
    print(f"Artifacts: {output_dir}")
    return 0


def _save_live_execution(session: ReplayConfigurationSession, output_dir: Path, clip_id: str) -> None:
    run_id = f"live_{session.run_number:03d}_n{session.active_n}"
    run_dir = output_dir / "configuration_live_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    configuration_snapshot_path = run_dir / "effective_configuration_config.yaml"
    event_snapshot_path = run_dir / "effective_event_config.yaml"
    if session.config_path is not None:
        with session.config_path.open("r", encoding="utf-8") as handle:
            effective_configuration = yaml.safe_load(handle) or {}
    else:
        effective_configuration = {}
    effective_configuration.setdefault("replay", {})["clip_id"] = clip_id
    effective_configuration.setdefault("replay", {})["source_config"] = session.settings.source_config
    effective_configuration.setdefault("replay", {})["frames"] = session.settings.frames
    effective_configuration.setdefault("replay", {})["fps"] = session.settings.fps
    effective_configuration.setdefault("replay", {})["time_base_s"] = session.settings.time_base_s
    effective_configuration.setdefault("rule", {})["confirmation_frames"] = session.active_n
    with configuration_snapshot_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(effective_configuration, handle, sort_keys=False)
    _write_effective_event_config(
        _resolve_event_path(session.config_path or DEFAULT_CONFIG, None),
        event_snapshot_path,
        session.active_n,
    )
    events = []
    for alert in session.result.alerts:
        match = next((item for item in session.result.matches if item.alert_id == alert.alert_id), None)
        events.append(
            {
                "alert_id": alert.alert_id,
                "reference_id": match.reference_id if match else None,
                "first_indication_frame": alert.first_indication_frame,
                "confirmation_frame": alert.confirmation_frame,
                "confirmation_time_s": session.settings.time_base_s + alert.confirmation_frame / session.settings.fps,
                "start_frame": alert.start_frame,
                "end_frame_exclusive": alert.end_frame,
                "temporal_iou": match.iou if match else None,
            }
        )
    manifest = {
        "run_id": run_id,
        "clip_id": clip_id,
        "temporal_base": {"first_frame": 0, "time_base_s": session.settings.time_base_s, "fps": session.settings.fps},
        "effective_configuration": {
            "confirmation_frames": session.active_n,
            "frames": session.settings.frames,
            "fps": session.settings.fps,
            "time_base_s": session.settings.time_base_s,
            "source_config": session.settings.source_config,
        },
        "effective_config_files": {
            "configuration": configuration_snapshot_path.name,
            "event_replay": event_snapshot_path.name,
        },
        "replay_restarted_at_frame": 0,
        "metrics": {
            "tp": len(session.result.matches),
            "fp": len(session.result.false_positive_alert_ids),
            "fn": len(session.result.missed_reference_ids),
        },
        "missed_reference_ids": list(session.result.missed_reference_ids),
        "outputs": {"event_csv": "events.csv"},
        "events": events,
    }
    with (run_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    with (run_dir / "events.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0]) if events else ["alert_id", "confirmation_frame", "confirmation_time_s"])
        writer.writeheader()
        writer.writerows(events)


def run_interactive(config_path: Path, event_config_path: Path, output_dir: Path) -> int:
    settings = load_replay_settings(config_path)
    source_config = load_event_config(event_config_path)
    session = ReplayConfigurationSession(settings, source_config, config_path)
    scene = EventReplayFixture(source_config)
    _save_live_execution(session, output_dir, settings.clip_id)
    show_live_session(
        session,
        scene,
        on_new_run=lambda: _save_live_execution(session, output_dir, session.settings.clip_id),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Configuration live configuration reload and reproducible replay")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--event-config", type=Path, help="override the source Event replay config")
    parser.add_argument("--headless", action="store_true", help="run A/B/A config sequence and export comparison")
    parser.add_argument("--manual-n", type=int, help="run one additional confirmation threshold for the manual exercise")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    event_config_path = _resolve_event_path(args.config, args.event_config)
    if args.headless:
        return run_headless(args.config, event_config_path, args.output_dir, args.manual_n)
    if args.manual_n is not None:
        parser.error("--manual-n requires --headless")
    return run_interactive(args.config, event_config_path, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
