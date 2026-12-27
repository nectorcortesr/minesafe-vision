"""Detection synthetic detection, annotation, threshold tuning, and evaluation."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

from minesafe.perception.hsv_detector import (
    HSVComponentDetector,
    HSVDetectorConfig,
    filter_by_shape,
)
from minesafe.evaluation.detection_metrics import (
    DetectionMetrics,
    aggregate_metrics,
    evaluate_boxes,
)
from minesafe.perception.synthetic_detections import (
    Box,
    SyntheticDetectionConfig,
    SyntheticDetectionFrame,
    SyntheticDetectionClip,
    load_synthetic_detection_config,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "perception" / "detection_benchmark.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "perception" / "detection"


@dataclass(frozen=True)
class DetectionExperimentConfig:
    source: SyntheticDetectionConfig
    detector: HSVDetectorConfig
    iou_threshold: float
    shape_ratio_candidates: tuple[float, ...]
    expected_development_threshold: float


@dataclass(frozen=True)
class FrameEvaluation:
    source: SyntheticDetectionFrame
    color_boxes: tuple[Box, ...]
    color_metrics: DetectionMetrics
    shape_boxes: tuple[Box, ...]
    shape_metrics: DetectionMetrics
    mask: Any
    shape_threshold: float


@dataclass(frozen=True)
class ClipEvaluation:
    name: str
    frames: tuple[FrameEvaluation, ...]
    color_total: DetectionMetrics
    shape_total: DetectionMetrics
    unobserved_frames: int


def load_experiment_config(path: str | Path) -> DetectionExperimentConfig:
    source_config = load_synthetic_detection_config(path)
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    detector = data.get("detector", {})
    return DetectionExperimentConfig(
        source=source_config,
        detector=HSVDetectorConfig(
            hsv_lower=tuple(int(value) for value in detector.get("hsv_lower", [12, 160, 120])),
            hsv_upper=tuple(int(value) for value in detector.get("hsv_upper", [32, 255, 255])),
            min_component_area_px=int(detector.get("min_component_area_px", 100)),
        ),
        iou_threshold=float(detector.get("iou_threshold", 0.5)),
        shape_ratio_candidates=tuple(float(value) for value in detector.get("shape_ratio_candidates", [0.5, 1.0, 1.5, 2.1])),
        expected_development_threshold=float(detector.get("expected_development_threshold", 1.5)),
    )


def evaluate_source_frames(
    source_frames: list[SyntheticDetectionFrame],
    detector: HSVComponentDetector,
    shape_threshold: float,
    iou_threshold: float,
) -> list[FrameEvaluation]:
    evaluated: list[FrameEvaluation] = []
    for source_frame in source_frames:
        color_boxes, mask = detector.propose(source_frame.image_bgr)
        shape_boxes = filter_by_shape(color_boxes, shape_threshold)
        visible_truth = (
            [source_frame.annotation.pedestrian_box_xyxy]
            if source_frame.annotation.visible and source_frame.annotation.pedestrian_box_xyxy is not None
            else []
        )
        evaluated.append(
            FrameEvaluation(
                source=source_frame,
                color_boxes=tuple(color_boxes),
                color_metrics=evaluate_boxes(color_boxes, visible_truth, iou_threshold),
                shape_boxes=tuple(shape_boxes),
                shape_metrics=evaluate_boxes(shape_boxes, visible_truth, iou_threshold),
                mask=mask,
                shape_threshold=shape_threshold,
            )
        )
    return evaluated


def tune_shape_threshold(
    development_frames: list[SyntheticDetectionFrame],
    detector: HSVComponentDetector,
    candidates: tuple[float, ...],
    iou_threshold: float,
) -> tuple[float, list[tuple[float, DetectionMetrics]]]:
    """Choose the strictest development threshold that keeps every visible person."""
    proposals = [detector.propose(frame.image_bgr)[0] for frame in development_frames]
    visible_truth = [
        [frame.annotation.pedestrian_box_xyxy]
        if frame.annotation.visible and frame.annotation.pedestrian_box_xyxy is not None
        else []
        for frame in development_frames
    ]
    sweep: list[tuple[float, DetectionMetrics]] = []
    for threshold in sorted(set(candidates)):
        frame_metrics = [
            evaluate_boxes(filter_by_shape(boxes, threshold), truth, iou_threshold)
            for boxes, truth in zip(proposals, visible_truth)
        ]
        sweep.append((threshold, aggregate_metrics(frame_metrics)))
    eligible = [
        (threshold, metrics)
        for threshold, metrics in sweep
        if metrics.fn == 0 and metrics.recall == 1.0
    ]
    if not eligible:
        raise ValueError("No candidate shape threshold preserves all visible development pedestrians")
    return max(eligible, key=lambda item: item[0])[0], sweep


def _box_json(box: Box | None) -> str:
    return "" if box is None else json.dumps(list(box), separators=(",", ":"))


def _boxes_json(boxes: tuple[Box, ...] | list[Box]) -> str:
    return json.dumps([list(box) for box in boxes], separators=(",", ":"))


def _metric_fields(metrics: DetectionMetrics) -> dict[str, str | int]:
    return {
        "tp": metrics.tp,
        "fp": metrics.fp,
        "fn": metrics.fn,
        "precision": f"{metrics.precision:.6f}",
        "recall": "" if metrics.recall is None else f"{metrics.recall:.6f}",
    }


def _write_annotation_csv(path: Path, clip: SyntheticDetectionClip) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "frame",
            "timestamp_s",
            "class_id",
            "bbox_xyxy_px",
            "visibility",
            "position_status",
            "footpoint_x_px",
            "footpoint_y_px",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame_index in range(clip.spec.frames):
            annotation = clip.frame(frame_index).annotation
            footpoint = annotation.footpoint_px
            writer.writerow(
                {
                    "frame": annotation.frame_index,
                    "timestamp_s": f"{annotation.timestamp_s:.3f}",
                    "class_id": "pedestrian",
                    "bbox_xyxy_px": _box_json(annotation.pedestrian_box_xyxy),
                    "visibility": "visible" if annotation.visible else "not_visible",
                    "position_status": "observed" if annotation.visible else "UNKNOWN",
                    "footpoint_x_px": "" if footpoint is None else f"{footpoint[0]:.1f}",
                    "footpoint_y_px": "" if footpoint is None else f"{footpoint[1]:.1f}",
                }
            )


def _write_metrics_csv(path: Path, evaluations: list[ClipEvaluation]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "clip",
        "frame",
        "timestamp_s",
        "annotation_visibility",
        "position_status",
        "ground_truth_xyxy_px",
        "color_boxes_xyxy_px",
        "color_box_count",
        "color_tp",
        "color_fp",
        "color_fn",
        "color_precision",
        "color_recall",
        "shape_ratio_threshold",
        "shape_boxes_xyxy_px",
        "shape_box_count",
        "shape_tp",
        "shape_fp",
        "shape_fn",
        "shape_precision",
        "shape_recall",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for clip in evaluations:
            for result in clip.frames:
                annotation = result.source.annotation
                row: dict[str, str | int] = {
                    "clip": clip.name,
                    "frame": annotation.frame_index,
                    "timestamp_s": f"{annotation.timestamp_s:.3f}",
                    "annotation_visibility": "visible" if annotation.visible else "not_visible",
                    "position_status": "observed" if annotation.visible else "UNKNOWN",
                    "ground_truth_xyxy_px": _box_json(annotation.pedestrian_box_xyxy),
                    "color_boxes_xyxy_px": _boxes_json(result.color_boxes),
                    "color_box_count": len(result.color_boxes),
                    "shape_ratio_threshold": f"{result.shape_threshold:.2f}",
                    "shape_boxes_xyxy_px": _boxes_json(result.shape_boxes),
                    "shape_box_count": len(result.shape_boxes),
                }
                row.update({f"color_{key}": value for key, value in _metric_fields(result.color_metrics).items()})
                row.update({f"shape_{key}": value for key, value in _metric_fields(result.shape_metrics).items()})
                writer.writerow(row)


def _write_calibration_csv(path: Path, sweep: list[tuple[float, DetectionMetrics]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("shape_ratio_threshold", "tp", "fp", "fn", "precision", "recall", "keeps_all_visible_people"))
        writer.writeheader()
        for threshold, metrics in sweep:
            writer.writerow(
                {
                    "shape_ratio_threshold": f"{threshold:.2f}",
                    **_metric_fields(metrics),
                    "keeps_all_visible_people": str(metrics.fn == 0 and metrics.recall == 1.0).lower(),
                }
            )


def _write_raw_video(path: Path, clip: SyntheticDetectionClip, fps: int, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {path}")
    try:
        for frame_index in range(clip.spec.frames):
            writer.write(clip.frame(frame_index).image_bgr)
    finally:
        writer.release()


def _report_sweep(sweep: list[tuple[float, DetectionMetrics]], selected: float) -> None:
    print("Development threshold sweep (reserved clip has not been evaluated yet):")
    for threshold, metrics in sweep:
        marker = " <- selected" if threshold == selected else ""
        recall = "n/a" if metrics.recall is None else f"{metrics.recall:.1%}"
        print(
            f"  h/w >= {threshold:.2f}: TP/FP/FN={metrics.tp}/{metrics.fp}/{metrics.fn}, "
            f"precision={metrics.precision:.1%}, recall={recall}{marker}"
        )


def _summary(clip: ClipEvaluation) -> str:
    color, shape = clip.color_total, clip.shape_total
    color_recall = "n/a" if color.recall is None else f"{color.recall:.1%}"
    shape_recall = "n/a" if shape.recall is None else f"{shape.recall:.1%}"
    return (
        f"{clip.name}: color TP/FP/FN={color.tp}/{color.fp}/{color.fn}, "
        f"precision={color.precision:.1%}, recall={color_recall}; "
        f"shape TP/FP/FN={shape.tp}/{shape.fp}/{shape.fn}, "
        f"precision={shape.precision:.1%}, recall={shape_recall}; "
        f"unobserved frames={clip.unobserved_frames}"
    )


def _build_clip_evaluation(
    name: str,
    source_frames: list[SyntheticDetectionFrame],
    detector: HSVComponentDetector,
    threshold: float,
    iou_threshold: float,
) -> ClipEvaluation:
    frame_evaluations = evaluate_source_frames(source_frames, detector, threshold, iou_threshold)
    return ClipEvaluation(
        name=name,
        frames=tuple(frame_evaluations),
        color_total=aggregate_metrics([frame.color_metrics for frame in frame_evaluations]),
        shape_total=aggregate_metrics([frame.shape_metrics for frame in frame_evaluations]),
        unobserved_frames=sum(not frame.source.annotation.visible for frame in frame_evaluations),
    )


def _export(
    output_dir: Path,
    source_config: SyntheticDetectionConfig,
    clips: dict[str, SyntheticDetectionClip],
    evaluations: list[ClipEvaluation],
    sweep: list[tuple[float, DetectionMetrics]],
    iou_threshold: float,
) -> None:
    from minesafe.visualization.detection_benchmark import DetectionBenchmarkViewer

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, clip in clips.items():
        _write_raw_video(output_dir / f"detection_{name}.mp4", clip, source_config.fps, source_config.width, source_config.height)
        _write_annotation_csv(output_dir / f"detection_annotations_{name}.csv", clip)
    _write_calibration_csv(output_dir / "detection_development_threshold_sweep.csv", sweep)
    _write_metrics_csv(output_dir / "detection_detection_metrics.csv", evaluations)

    evaluation_by_name = {clip.name: clip for clip in evaluations}
    for clip_name, frame_index, output_name in (
        ("reserved", 4, "detection_reserved_frame04.png"),
        ("challenge", 4, "detection_challenge_frame04.png"),
    ):
        result = evaluation_by_name[clip_name].frames[frame_index]
        visualizer = DetectionBenchmarkViewer(iou_threshold)
        image = visualizer.render_comparison(
            result,
            evaluation_by_name[clip_name],
            selected_rule="shape",
        )
        path = output_dir / output_name
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Could not write Detection PNG: {path}")


def run_headless(
    config_path: Path,
    output_dir: Path,
    development_threshold_override: float | None = None,
) -> int:
    config = load_experiment_config(config_path)
    detector = HSVComponentDetector(config.detector)
    development_clip = SyntheticDetectionClip(config.source, config.source.clips["development"])
    development_frames = [development_clip.frame(index) for index in range(development_clip.spec.frames)]
    selected_threshold, sweep = tune_shape_threshold(
        development_frames,
        detector,
        config.shape_ratio_candidates,
        config.iou_threshold,
    )
    if abs(selected_threshold - config.expected_development_threshold) > 1e-9:
        raise RuntimeError(
            f"Development selected {selected_threshold:.2f}; expected frozen threshold "
            f"{config.expected_development_threshold:.2f}"
        )
    _report_sweep(sweep, selected_threshold)

    development_display_threshold = (
        selected_threshold if development_threshold_override is None else development_threshold_override
    )
    development_eval = _build_clip_evaluation(
        "development",
        development_frames,
        detector,
        development_display_threshold,
        config.iou_threshold,
    )
    if development_threshold_override is not None:
        print(
            f"Development-only ablation: h/w >= {development_threshold_override:.2f}; "
            f"reserved and challenge remain frozen at {selected_threshold:.2f}"
        )

    # The held-out clip is created and evaluated only after development tuning is complete.
    reserved_clip = SyntheticDetectionClip(config.source, config.source.clips["reserved"])
    reserved_frames = [reserved_clip.frame(index) for index in range(reserved_clip.spec.frames)]
    reserved_eval = _build_clip_evaluation(
        "reserved", reserved_frames, detector, selected_threshold, config.iou_threshold
    )
    challenge_clip = SyntheticDetectionClip(config.source, config.source.clips["challenge"])
    challenge_frames = [challenge_clip.frame(index) for index in range(challenge_clip.spec.frames)]
    challenge_eval = _build_clip_evaluation(
        "challenge", challenge_frames, detector, selected_threshold, config.iou_threshold
    )
    clips = {
        "development": development_clip,
        "reserved": reserved_clip,
        "challenge": challenge_clip,
    }
    evaluations = [development_eval, reserved_eval, challenge_eval]
    _export(
        output_dir,
        config.source,
        clips,
        evaluations,
        sweep,
        config.iou_threshold,
    )
    for result in evaluations:
        print(_summary(result))
    print(f"IoU match threshold: {config.iou_threshold:.2f}")
    print(f"Frozen reserved shape threshold: h/w >= {selected_threshold:.2f}")
    print(f"Artifacts: {output_dir}")
    return 0


def run_interactive(config_path: Path) -> int:
    from minesafe.visualization.detection_benchmark import DetectionBenchmarkViewer

    config = load_experiment_config(config_path)
    detector = HSVComponentDetector(config.detector)
    dev_clip = SyntheticDetectionClip(config.source, config.source.clips["development"])
    dev_frames = [dev_clip.frame(index) for index in range(dev_clip.spec.frames)]
    threshold, sweep = tune_shape_threshold(
        dev_frames, detector, config.shape_ratio_candidates, config.iou_threshold
    )
    _report_sweep(sweep, threshold)
    if abs(threshold - config.expected_development_threshold) > 1e-9:
        raise RuntimeError("Development calibration did not reproduce the configured frozen threshold")
    reserved = SyntheticDetectionClip(config.source, config.source.clips["reserved"])
    source_frames = [reserved.frame(index) for index in range(reserved.spec.frames)]
    evaluations = _build_clip_evaluation(
        "reserved", source_frames, detector, threshold, config.iou_threshold
    )
    visualizer = DetectionBenchmarkViewer(config.iou_threshold)
    index = 0
    paused = False
    active_rule = "shape"
    title = "MineSafe Vision | Detection detections and annotations"
    while True:
        current = evaluations.frames[index]
        cv2.imshow(title, visualizer.render(current, evaluations, active_rule))
        key = cv2.waitKey(0 if paused else max(1, round(1000 / config.source.fps))) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in (ord("n"), ord(".")) and paused:
            index = (index + 1) % len(evaluations.frames)
        elif key == ord("f"):
            active_rule = "color" if active_rule == "shape" else "shape"
        elif key == ord("r"):
            index = 0
            paused = False
    cv2.destroyAllWindows()
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineSafe Vision Detection: evaluate color proposals against annotations")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true", help="export clips and metrics without a window")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--dev-threshold",
        type=float,
        default=None,
        help="show a development-only shape-filter ablation; held-out threshold stays frozen",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.headless or args.dev_threshold is not None:
        return run_headless(args.config, args.output_dir, args.dev_threshold)
    return run_interactive(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
