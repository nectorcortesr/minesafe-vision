"""Event runner: event-level zone alert evaluation and evidence exports."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
from pathlib import Path

import cv2

from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.temporal_events import (
    AlertEvent,
    PolicyResult,
    evaluate_all_policies,
    write_event_csv,
    write_state_stream_csv,
)
from minesafe.replay.event_fixture import EventConfig, EventReplayFixture, build_rule_input, load_event_config
from minesafe.visualization.temporal_events import TemporalEventViewer


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "evaluation" / "event_benchmark.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "events"


def _catalog(results: dict[int, PolicyResult]) -> list[tuple[int, AlertEvent]]:
    return [(n, alert) for n, result in sorted(results.items()) for alert in result.alerts]


def _summary(results: dict[int, PolicyResult], config: EventConfig) -> None:
    for n, result in sorted(results.items()):
        delays = ", ".join(f"{delay:.3f}s" for delay in result.delays_s) or "none"
        durations = ", ".join(f"{max(0, a.end_frame-a.start_frame)/config.fps:.3f}s" for a in result.alerts) or "none"
        print(
            f"N={n}: TP/FP/FN={len(result.matches)}/{len(result.false_positive_alert_ids)}/"
            f"{len(result.missed_reference_ids)}, precision={result.precision:.1%}, recall={result.recall:.1%}, "
            f"confirmation delays=[{delays}], alert durations=[{durations}], "
            f"observable={result.observable_frames}/{config.frames} ({result.observable_coverage:.1%}), "
            f"false alerts={list(result.false_positive_alert_ids)}, misses={list(result.missed_reference_ids)}"
        )
    hidden = ", ".join(
        f"[{interval.start_frame},{interval.end_frame})"
        for interval in config.not_observed
    )
    print(f"NOT_OBSERVED intervals: {hidden}; duration={sum(i.end_frame-i.start_frame for i in config.not_observed)/config.fps:.3f}s")


def _write_mp4(path: Path, frames: list, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("Cannot write an empty Event evidence clip")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _render_evidence_frame(
    scene: EventReplayFixture,
    frame_index: int,
    title: str,
    policy_n: int,
    alert: AlertEvent,
    fps: int,
) -> object:
    image = scene.render(frame_index)
    cv2.rectangle(image, (0, 36), (640, 68), (32, 38, 41), -1)
    cv2.putText(
        image,
        f"{title} | N={policy_n} {alert.alert_id} | first={alert.first_indication_frame} confirm={alert.confirmation_frame}",
        (10, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (243, 220, 157), 1, cv2.LINE_AA,
    )
    cv2.rectangle(image, (0, 327), (640, 359), (32, 38, 41), -1)
    cv2.putText(
        image,
        f"ALERT [{alert.start_frame},{alert.end_frame})  |  FRAME {frame_index:02d}  |  t={frame_index/fps:.2f}s",
        (10, 348), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (239, 243, 233), 1, cv2.LINE_AA,
    )
    return image


def _export_evidence_clips(
    output_dir: Path,
    config: EventConfig,
    scene: EventReplayFixture,
    results: dict[int, PolicyResult],
) -> list[Path]:
    written: list[Path] = []
    false_alert: tuple[int, AlertEvent] | None = None
    for n, result in sorted(results.items()):
        if result.false_positive_alert_ids:
            alert_id = result.false_positive_alert_ids[0]
            false_alert = (n, next(alert for alert in result.alerts if alert.alert_id == alert_id))
            break
    brief_reference = next((ref for ref in config.references if ref.event_id == "crossing_brief"), None)
    brief_match = None
    if brief_reference is not None:
        result = results.get(2)
        if result is not None:
            match = next((m for m in result.matches if m.reference_id == brief_reference.event_id), None)
            if match is not None:
                brief_match = (2, next(alert for alert in result.alerts if alert.alert_id == match.alert_id))
    cases: list[tuple[str, tuple[int, AlertEvent], int, int]] = []
    if false_alert is not None:
        n, alert = false_alert
        start = max(0, alert.first_indication_frame - config.clip_margin_frames)
        end = min(config.frames, max(alert.end_frame, alert.first_indication_frame + 1) + config.clip_margin_frames)
        cases.append(("false_alert", false_alert, start, end))
    if brief_match is not None and brief_reference is not None:
        n, alert = brief_match
        start = max(0, brief_reference.start_frame - config.clip_margin_frames)
        end = min(config.frames, brief_reference.end_frame + config.clip_margin_frames)
        cases.append(("brief_crossing", brief_match, start, end))
    for label, (n, alert), start, end in cases:
        path = output_dir / f"event_{label}_n{n}_{alert.alert_id.lower()}_frames{start:02d}_{end-1:02d}.mp4"
        frames = [
            _render_evidence_frame(
                scene,
                index,
                "FALSE ALERT EVIDENCE" if label == "false_alert" else "BRIEF CROSSING EVIDENCE",
                n,
                alert,
                config.fps,
            )
            for index in range(start, end)
        ]
        _write_mp4(path, frames, config.fps)
        written.append(path)
        print(f"Evidence clip: {path.name} | frames [{start},{end}) | {len(frames)/config.fps:.2f}s")
    return written


def run_headless(config_path: Path, output_dir: Path) -> int:
    config = load_event_config(config_path)
    states = build_rule_input(config)
    results = evaluate_all_policies(config, states)
    _summary(results, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_state_stream_csv(output_dir / "event_state_stream.csv", config, states, results)
    write_event_csv(output_dir / "event_events.csv", config, results)
    scene = EventReplayFixture(config)
    comparison = TemporalEventViewer().render(32, config, scene, results)
    png_path = output_dir / "event_timeline.png"
    if not cv2.imwrite(str(png_path), comparison):
        raise RuntimeError(f"Could not write Event timeline PNG: {png_path}")
    _export_evidence_clips(output_dir, config, scene, results)
    print(f"Artifacts: {output_dir}")
    return 0


def run_interactive(config_path: Path) -> int:
    config = load_event_config(config_path)
    states = build_rule_input(config)
    results = evaluate_all_policies(config, states)
    scene = EventReplayFixture(config)
    visualizer = TemporalEventViewer()
    catalog = _catalog(results)
    selected_index: int | None = 0 if catalog else None
    frame_index = 0
    paused = False
    window = "MineSafe Vision | Event Temporal Events"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            selected = None if selected_index is None else catalog[selected_index]
            cv2.imshow(window, visualizer.render(frame_index, config, scene, results, selected))
            key = cv2.waitKey(0 if paused else max(1, int(round(1000/config.fps)))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("n") and paused:
                frame_index = min(frame_index + 1, config.frames - 1)
            elif key == ord("a") and catalog:
                selected_index = 0 if selected_index is None else (selected_index + 1) % len(catalog)
            elif key == ord("v") and selected_index is not None:
                frame_index = max(0, catalog[selected_index][1].first_indication_frame - config.clip_margin_frames)
                paused = True
            elif key == ord("r"):
                config = load_event_config(config_path)
                states = build_rule_input(config)
                results = evaluate_all_policies(config, states)
                scene = EventReplayFixture(config)
                catalog = _catalog(results)
                selected_index = 0 if catalog else None
                frame_index = 0
            elif not paused:
                frame_index = (frame_index + 1) % config.frames
    finally:
        cv2.destroyWindow(window)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay and evaluate Event zone-alert events")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true", help="export event CSV, timeline PNG, and evidence clips")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.headless:
        return run_headless(args.config, args.output_dir)
    return run_interactive(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
