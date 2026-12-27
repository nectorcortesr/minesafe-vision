"""Tracking temporal association comparison over Detection image-only proposals."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT
DETECTION_PROJECT_ROOT = PROJECT_ROOT

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from minesafe.perception.detection_benchmark import PROJECT_ROOT as DETECTION_PROJECT_ROOT, load_experiment_config
from minesafe.perception.hsv_detector import HSVComponentDetector
from minesafe.evaluation.tracking_metrics import (
    TrackingInputFrame,
    TrackingScenarioMetrics,
    evaluate_tracker_run,
    write_reference_csv,
    write_tracking_csv,
)
from minesafe.perception.synthetic_tracks import TrackingConfig, TrackingScenarioConfig, SyntheticTrackingSource, load_tracking_config
from minesafe.perception.tracker import Detection, TemporalAssociator, TrackerConfig


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "perception" / "tracking_benchmark.yaml"
DEFAULT_DETECTION_CONFIG = DETECTION_PROJECT_ROOT / "configs" / "perception" / "detection_benchmark.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "perception" / "tracking"
METHODS = ("last_position", "constant_velocity")


@dataclass(frozen=True)
class TrackingRun:
    config: TrackingConfig
    scenario_name: str
    input_frames: list[TrackingInputFrame]
    metrics: dict[str, TrackingScenarioMetrics]


def _object_color_bgr(hsv: tuple[int, int, int]) -> tuple[int, int, int]:
    pixel = np.asarray([[hsv]], dtype=np.uint8)
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def make_input_frames(
    config: TrackingConfig,
    scenario: TrackingScenarioConfig,
    detector: HSVComponentDetector,
    object_color_bgr: tuple[int, int, int],
) -> list[TrackingInputFrame]:
    source = SyntheticTrackingSource(config, scenario, object_color_bgr)
    inputs: list[TrackingInputFrame] = []
    for frame_index in range(config.frames):
        source_frame = source.frame(frame_index)
        # The image-only Detection detector runs before any video encoding. No
        # simulator identity or annotation is passed to this call.
        boxes, mask = detector.propose(source_frame.image_bgr)
        if frame_index % 2 == 1:
            boxes.reverse()
        inputs.append(
            TrackingInputFrame(
                source=source_frame,
                detections_xyxy=tuple(boxes),
                mask=mask,
            )
        )
    return inputs


def run_scenario(
    config: TrackingConfig,
    scenario_name: str,
    detector: HSVComponentDetector,
    object_color_bgr: tuple[int, int, int],
    max_missing_frames: int,
) -> TrackingRun:
    scenario_config = config.scenarios[scenario_name]
    inputs = make_input_frames(config, scenario_config, detector, object_color_bgr)
    metrics: dict[str, TrackingScenarioMetrics] = {}
    for method in METHODS:
        tracker = TemporalAssociator(
            TrackerConfig(
                method=method,  # type: ignore[arg-type]
                max_missing_frames=max_missing_frames,
                max_distance_px_per_frame=config.max_distance_px_per_frame,
                bbox_width_px=config.bbox_width_px,
                bbox_height_px=config.bbox_height_px,
            )
        )
        tracking_frames = []
        for input_frame in inputs:
            detections = [
                Detection(box, ((box[0] + box[2]) / 2.0, float(box[3])))
                for box in input_frame.detections_xyxy
            ]
            tracking_frames.append(
                tracker.update(
                    input_frame.source.frame_index,
                    input_frame.source.timestamp_s,
                    detections,
                )
            )
        metrics[method] = evaluate_tracker_run(
            scenario_name,
            method,
            inputs,
            tracking_frames,
            reference_iou_threshold=config.reference_iou_threshold,
        )
    return TrackingRun(config, scenario_name, inputs, metrics)


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    if not frames:
        raise ValueError("Cannot export an empty Tracking replay")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _write_outputs(output_dir: Path, runs: list[TrackingRun], max_missing_frames: int) -> None:
    from minesafe.visualization.tracking import TrackingViewer

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_metrics: list[TrackingScenarioMetrics] = []
    visualizer = TrackingViewer()
    for run in runs:
        last_position = run.metrics["last_position"]
        constant_velocity = run.metrics["constant_velocity"]
        write_reference_csv(output_dir / f"tracking_reference_{run.scenario_name}.csv", run.input_frames)
        scenario_metrics = [last_position, constant_velocity]
        combined_metrics.extend(scenario_metrics)
        write_tracking_csv(
            output_dir / f"tracking_{run.scenario_name}_metrics.csv",
            scenario_metrics,
            max_missing_frames,
        )
        rendered = [
            visualizer.render(index, run.scenario_name, run.input_frames, last_position, constant_velocity)
            for index in range(len(run.input_frames))
        ]
        _write_mp4(output_dir / f"tracking_{run.scenario_name}_tracking.mp4", rendered, run.config.fps)
        if run.scenario_name == "nominal":
            frame12 = rendered[12]
            if not cv2.imwrite(str(output_dir / "tracking_frame12_comparison.png"), frame12):
                raise RuntimeError("Could not write Tracking nominal frame-12 PNG")
        else:
            evidence = visualizer.render_turnaround_evidence(
                run.input_frames,
                last_position,
                constant_velocity,
                first_frame=8,
                last_frame=12,
            )
            if not cv2.imwrite(str(output_dir / "tracking_turnaround_frames08_12.png"), evidence):
                raise RuntimeError("Could not write Tracking turnaround evidence PNG")
    write_tracking_csv(
        output_dir / "tracking_tracking_metrics.csv",
        combined_metrics,
        max_missing_frames,
    )


def _print_summary(run: TrackingRun, max_missing_frames: int) -> None:
    print(f"{run.scenario_name} replay: {len(run.input_frames)} frames at {run.config.fps} fps")
    print(f"max_missing_frames: {max_missing_frames}; hidden frames: 9-11; input detections carry no IDs")
    for method in METHODS:
        result = run.metrics[method]
        expiry = ", ".join(f"frame {frame}: ID {track_id}" for frame, track_id in result.expiration_events) or "none"
        switches = [
            f"{record.person_identity}@{record.frame_index} ({record.id_switch_reason})"
            for record in result.records
            if record.id_switch
        ]
        print(
            f"  {method}: associations {result.associated_visible_observations}/"
            f"{result.visible_reference_observations}, coverage={result.coverage:.1%}, "
            f"ID switches={result.id_switches}, switch events={switches or 'none'}, expirations={expiry}"
        )


def _make_runs(
    config_path: Path,
    detection_config_path: Path,
    max_missing_frames_override: int | None,
) -> tuple[TrackingConfig, int, list[TrackingRun]]:
    config = load_tracking_config(config_path)
    detector_config = load_experiment_config(detection_config_path)
    detector = HSVComponentDetector(detector_config.detector)
    object_color = _object_color_bgr(detector_config.source.object_hsv)
    max_missing = config.max_missing_frames if max_missing_frames_override is None else max_missing_frames_override
    if max_missing < 0:
        raise ValueError("max_missing_frames must be non-negative")
    runs = [
        run_scenario(config, name, detector, object_color, max_missing)
        for name in ("nominal", "turnaround")
    ]
    return config, max_missing, runs


def run_headless(
    config_path: Path,
    detection_config_path: Path,
    output_dir: Path,
    max_missing_frames_override: int | None = None,
) -> int:
    config, max_missing_frames, runs = _make_runs(config_path, detection_config_path, max_missing_frames_override)
    for run in runs:
        _print_summary(run, max_missing_frames)
    _write_outputs(output_dir, runs, max_missing_frames)
    print(f"Artifacts: {output_dir}")
    return 0


def run_interactive(config_path: Path, detection_config_path: Path, max_missing_frames_override: int | None = None) -> int:
    from minesafe.visualization.tracking import TrackingViewer

    config, max_missing_frames, runs = _make_runs(config_path, detection_config_path, max_missing_frames_override)
    nominal = runs[0]
    visualizer = TrackingViewer()
    index = 0
    paused = False
    title = "MineSafe Vision | Tracking temporal association"
    while True:
        image = visualizer.render(
            index,
            nominal.scenario_name,
            nominal.input_frames,
            nominal.metrics["last_position"],
            nominal.metrics["constant_velocity"],
        )
        cv2.imshow(title, image)
        key = cv2.waitKey(0 if paused else max(1, round(1000 / config.fps))) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in (ord("n"), ord(".")) and paused:
            index = (index + 1) % config.frames
        elif key == ord("r"):
            index = 0
            paused = False
    cv2.destroyAllWindows()
    _print_summary(nominal, max_missing_frames)
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineSafe Vision Tracking: compare tracking through occlusion")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--detection-config", type=Path, default=DEFAULT_DETECTION_CONFIG)
    parser.add_argument("--headless", action="store_true", help="export videos and CSVs without opening a window")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-missing-frames", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.headless:
        return run_headless(args.config, args.detection_config, args.output_dir, args.max_missing_frames)
    return run_interactive(args.config, args.detection_config, args.max_missing_frames)


if __name__ == "__main__":
    raise SystemExit(main())
