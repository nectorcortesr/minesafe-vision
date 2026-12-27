"""pixel-space intrusion workflow: pixel-space pedestrian intrusion rules with explicit unknown spans."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from minesafe.replay.frame_source import SyntheticMineFrameSource
from minesafe.datasets.annotation_reader import (
    BOX_FIELDS,
    MANIFEST_PATH,
    PROJECT_ROOT,
    open_annotation_alignment_replay,
    index_annotation_rows,
)
from minesafe.datasets.synthetic_sequences import (
    ANNOTATION_FIELDS,
    DEFAULT_CONFIG as SEQUENCE_CONFIG,
    SyntheticSequenceConfig,
    SyntheticSequenceSpec,
    load_sequence_config,
)
from minesafe.visualization.intrusion import render_d03_frame


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "intrusion" / "pixel_baseline.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "intrusion" / "pixel_baseline"
VALID_STATES = {"OUTSIDE", "INSIDE", "UNKNOWN"}
EVENT_KINDS = {"ENTRY", "EXIT"}
CONTROLLED_ANNOTATION_FIELDS = (*ANNOTATION_FIELDS, "support_visible")
CSV_FIELDS = (
    "sequence_id",
    "partition",
    "frame_id",
    "video_time_s",
    "visibility",
    "support_x_px",
    "support_y_px",
    "state_raw",
    "state_a",
    "state_b",
    "reference_state",
    "events_a",
    "events_b",
    "reference_events",
)


@dataclass(frozen=True)
class PixelIntrusionConfig:
    width: int
    height: int
    fps: int
    polygon_px: tuple[tuple[float, float], ...]
    include_boundary: bool
    sequence_id: str
    scenario_id: str
    partition: str
    seed: int
    support_points_px: tuple[tuple[float, float] | None, ...]
    reference_states: tuple[str, ...]
    reference_events: tuple[dict[str, Any], ...]
    reference_unknown_segments: tuple[dict[str, int], ...]
    source_config: Path
    manifest_path: Path

    @property
    def frames(self) -> int:
        return len(self.support_points_px)


def load_pixel_intrusion_config(path: str | Path = DEFAULT_CONFIG) -> PixelIntrusionConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        document: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = document.get("replay", {})
    fixture = document.get("controlled_fixture", {})
    dataset = document.get("dataset", {})
    polygon = tuple(tuple(float(v) for v in point) for point in replay.get("polygon_px", []))
    points = tuple(
        None if point is None else (float(point[0]), float(point[1]))
        for point in fixture.get("support_points_px", [])
    )
    reference_states = tuple(str(value) for value in fixture.get("reference_states", []))
    reference_events = tuple(
        {"kind": str(item["kind"]).upper(), "frame_id": int(item["frame_id"])}
        for item in fixture.get("reference_events", [])
    )
    reference_unknown_segments = tuple(
        {
            "first_frame_id": int(item["first_frame_id"]),
            "last_frame_id": int(item["last_frame_id"]),
        }
        for item in fixture.get("reference_unknown_segments", [])
    )
    source_config = Path(dataset.get("source_config", "configs/intrusion/synthetic_sequences.yaml"))
    manifest_path = Path(dataset.get("manifest", "data/manifests/sequence_manifest.yaml"))
    if not source_config.is_absolute():
        source_config = PROJECT_ROOT / source_config
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path

    config = PixelIntrusionConfig(
        width=int(replay.get("width", 640)),
        height=int(replay.get("height", 360)),
        fps=int(replay.get("fps", 20)),
        polygon_px=polygon,
        include_boundary=bool(replay.get("include_boundary", True)),
        sequence_id=str(fixture.get("sequence_id", "controlled-support-occlusion-seed-303")),
        scenario_id=str(fixture.get("scenario_id", "support-point-occlusion-v1")),
        partition=str(fixture.get("partition", "development")),
        seed=int(fixture.get("seed", 303)),
        support_points_px=points,
        reference_states=reference_states,
        reference_events=reference_events,
        reference_unknown_segments=reference_unknown_segments,
        source_config=source_config,
        manifest_path=manifest_path,
    )
    if config.width <= 0 or config.height <= 0 or config.fps <= 0:
        raise ValueError("pixel-space intrusion workflow width, height, and FPS must be positive")
    if len(config.polygon_px) < 3:
        raise ValueError("pixel-space intrusion workflow polygon_px must contain at least three vertices")
    if not config.support_points_px or len(config.reference_states) != config.frames:
        raise ValueError("controlled fixture points and reference states must have equal non-zero lengths")
    if any(state not in VALID_STATES for state in config.reference_states):
        raise ValueError("reference_states entries must be OUTSIDE, INSIDE, or UNKNOWN")
    if config.partition != "development":
        raise ValueError("the six-frame controlled reference fixture must stay in the development split")
    if any(event["kind"] not in EVENT_KINDS or event["frame_id"] not in range(config.frames) for event in config.reference_events):
        raise ValueError("reference events must have ENTRY/EXIT kinds and valid frame IDs")
    if any(
        segment["first_frame_id"] < 0
        or segment["last_frame_id"] >= config.frames
        or segment["last_frame_id"] < segment["first_frame_id"]
        for segment in config.reference_unknown_segments
    ):
        raise ValueError("reference unknown segments must be valid inclusive frame ranges")
    return config


def classify_support_point(
    support_point_px: tuple[float, float] | None,
    polygon_px: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    include_boundary: bool = True,
) -> str:
    """Classify the bottom-center support point in original-frame pixels."""
    if support_point_px is None:
        return "UNKNOWN"
    try:
        x, y = float(support_point_px[0]), float(support_point_px[1])
    except (TypeError, ValueError, IndexError):
        return "UNKNOWN"
    if not math.isfinite(x) or not math.isfinite(y):
        return "UNKNOWN"
    contour = np.asarray(polygon_px, dtype=np.float32).reshape((-1, 1, 2))
    signed_distance = float(cv2.pointPolygonTest(contour, (x, y), False))
    if signed_distance > 0 or (signed_distance == 0 and include_boundary):
        return "INSIDE"
    return "OUTSIDE"


def support_point_from_annotation(row: dict[str, Any]) -> tuple[float, float] | None:
    """Return center-bottom of a valid xyxy box, or UNKNOWN when unsupported."""
    if str(row.get("visibility", "")) != "VISIBLE":
        return None
    if "support_visible" in row and str(row["support_visible"]).strip().lower() not in {"true", "1", "yes"}:
        return None
    try:
        x1, y1, x2, y2 = (float(row[field]) for field in BOX_FIELDS)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    if x2 < x1 or y2 < y1:
        return None
    return ((x1 + x2) / 2.0, y2)


def make_frame_record(
    sequence_id: str,
    partition: str,
    frame_id: int,
    fps: int,
    row: dict[str, Any],
    polygon_px: tuple[tuple[float, float], ...],
    include_boundary: bool,
    reference_state: str,
) -> dict[str, Any]:
    point = support_point_from_annotation(row)
    raw_state = classify_support_point(point, polygon_px, include_boundary)
    state_a = "OUTSIDE" if raw_state == "UNKNOWN" else raw_state
    return {
        "sequence_id": sequence_id,
        "partition": partition,
        "frame_id": int(frame_id),
        "video_time_s": frame_id / fps,
        "visibility": str(row.get("visibility", "INVALID")),
        "support_x_px": None if point is None else point[0],
        "support_y_px": None if point is None else point[1],
        "state_raw": raw_state,
        "state_a": state_a,
        "state_b": raw_state,
        "reference_state": reference_state,
        "events_a": "",
        "events_b": "",
        "reference_events": "",
    }


def derive_events(records: Iterable[dict[str, Any]], state_key: str) -> list[dict[str, Any]]:
    """Find known-state transitions only across adjacent frame IDs in one sequence."""
    ordered = sorted(records, key=lambda row: (row["sequence_id"], int(row["frame_id"])))
    events: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None
    for record in ordered:
        if previous is None or record["sequence_id"] != previous["sequence_id"]:
            previous = record
            continue
        current_id = int(record["frame_id"])
        previous_id = int(previous["frame_id"])
        if current_id != previous_id + 1:
            previous = record
            continue
        before = str(previous[state_key])
        after = str(record[state_key])
        if before == "OUTSIDE" and after == "INSIDE":
            events.append({"kind": "ENTRY", "frame_id": current_id, "video_time_s": float(record["video_time_s"])})
        elif before == "INSIDE" and after == "OUTSIDE":
            events.append({"kind": "EXIT", "frame_id": current_id, "video_time_s": float(record["video_time_s"])})
        previous = record
    return events


def group_unknown_segments(records: Iterable[dict[str, Any]], fps: int) -> list[dict[str, Any]]:
    """Group UNKNOWN frames, splitting a span whenever frame IDs have a gap."""
    ordered = sorted(records, key=lambda row: (row["sequence_id"], int(row["frame_id"])))
    segments: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []

    def close_segment() -> None:
        if not active:
            return
        first, last = int(active[0]["frame_id"]), int(active[-1]["frame_id"])
        segments.append(
            {
                "sequence_id": active[0]["sequence_id"],
                "first_frame_id": first,
                "last_frame_id": last,
                "frame_count": len(active),
                "duration_s": len(active) / fps,
            }
        )
        active.clear()

    for record in ordered:
        if record.get("state_b") != "UNKNOWN":
            close_segment()
            continue
        if active and (
            record["sequence_id"] != active[-1]["sequence_id"]
            or int(record["frame_id"]) != int(active[-1]["frame_id"]) + 1
        ):
            close_segment()
        active.append(record)
    close_segment()
    return segments


def score_events(
    predicted: Iterable[dict[str, Any]], reference: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    predicted_keys = {(str(event["kind"]), int(event["frame_id"])) for event in predicted}
    reference_keys = {(str(event["kind"]), int(event["frame_id"])) for event in reference}
    matched = predicted_keys & reference_keys
    false_positive = predicted_keys - reference_keys
    false_negative = reference_keys - predicted_keys
    return {
        "tp": len(matched),
        "fp": len(false_positive),
        "fn": len(false_negative),
        "matched": [
            {"kind": kind, "frame_id": frame_id}
            for kind, frame_id in sorted(matched, key=lambda item: (item[1], item[0]))
        ],
        "false_positive": [
            {"kind": kind, "frame_id": frame_id}
            for kind, frame_id in sorted(false_positive, key=lambda item: (item[1], item[0]))
        ],
        "false_negative": [
            {"kind": kind, "frame_id": frame_id}
            for kind, frame_id in sorted(false_negative, key=lambda item: (item[1], item[0]))
        ],
    }


def _event_list_from_config(events: Iterable[dict[str, Any]], fps: int) -> list[dict[str, Any]]:
    return [
        {"kind": str(event["kind"]), "frame_id": int(event["frame_id"]), "video_time_s": int(event["frame_id"]) / fps}
        for event in events
    ]


def _format_events(events: Iterable[dict[str, Any]]) -> str:
    return ", ".join("{} f{}".format(event["kind"], event["frame_id"]) for event in events) or "none"


def _rectangle_contains_inclusive(
    point: tuple[float, float], polygon_px: tuple[tuple[float, float], ...]
) -> bool:
    """Independent analytic reference for the configured axis-aligned rectangle."""
    unique_vertices = set(polygon_px)
    if len(unique_vertices) != 4:
        raise ValueError("simulator reference evaluation expects a four-corner axis-aligned zone")
    xs = [point[0] for point in polygon_px]
    ys = [point[1] for point in polygon_px]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    corners = {(min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)}
    if unique_vertices != corners:
        raise ValueError("simulator reference evaluation requires an axis-aligned rectangle")
    return min_x <= point[0] <= max_x and min_y <= point[1] <= max_y


def _dataset_reference_states(
    sequence: SyntheticSequenceSpec,
    config: SyntheticSequenceConfig,
    polygon_px: tuple[tuple[float, float], ...],
) -> list[str]:
    states: list[str] = []
    for frame_id in range(config.frames):
        if frame_id in sequence.occluded_frames:
            states.append("UNKNOWN")
            continue
        truth_point = (
            sequence.start_x_px + sequence.step_x_px * frame_id,
            sequence.foot_y_px,
        )
        states.append("INSIDE" if _rectangle_contains_inclusive(truth_point, polygon_px) else "OUTSIDE")
    return states


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"OpenCV could not write {path}")


def _write_controlled_fixture(config: PixelIntrusionConfig, output_dir: Path) -> tuple[list[np.ndarray], list[dict[str, str]]]:
    """Render the six-frame controlled scene and its separate keyed annotations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "controlled_development.mp4"
    annotation_path = output_dir / "controlled_development_annotations.csv"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), float(config.fps), (config.width, config.height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not create controlled replay: {video_path}")
    source = SyntheticMineFrameSource(config.width, config.height)
    rng = np.random.Generator(np.random.PCG64(config.seed))
    rows: list[dict[str, str]] = []
    try:
        for frame_id, support in enumerate(config.support_points_px):
            render_point = support if support is not None else (250, 280)
            frame = source.read(frame_id, (round(render_point[0]), round(render_point[1])))
            for _ in range(8):
                x = int(rng.integers(18, 170))
                y = int(rng.integers(290, 350))
                radius = int(rng.integers(2, 5))
                cv2.circle(frame, (x, y), radius, (81, 87, 84), -1, cv2.LINE_AA)
            if support is None:
                # A static foreground berm fully covers the synthetic pedestrian.
                cv2.fillPoly(frame, [np.asarray([[218, 194], [274, 201], [269, 303], [215, 295]], np.int32)], (61, 75, 82))
                cv2.line(frame, (224, 220), (269, 226), (123, 133, 133), 2, cv2.LINE_AA)
                cv2.putText(frame, "OCCLUSION", (220, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (218, 222, 213), 1, cv2.LINE_AA)
                visibility = "NOT_OBSERVED"
                box: tuple[int | str, ...] = ("", "", "", "")
                support_visible = "false"
            else:
                visibility = "VISIBLE"
                foot_x, foot_y = support
                box = (round(foot_x - 20), round(foot_y - 80), round(foot_x + 20), round(foot_y))
                support_visible = "true"
            cv2.putText(frame, f"{config.sequence_id} | SIMULATION", (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.42, (242, 239, 223), 1, cv2.LINE_AA)
            writer.write(frame)
            row = {
                "sequence_id": config.sequence_id,
                "scenario_id": config.scenario_id,
                "partition": config.partition,
                "seed": str(config.seed),
                "frame_id": str(frame_id),
                "timestamp_s": f"{frame_id / config.fps:.3f}",
                "object_id": "pedestrian-01",
                "class_id": "pedestrian",
                "visibility": visibility,
                "support_visible": support_visible,
                **dict(zip(BOX_FIELDS, map(str, box))),
            }
            rows.append(row)
    finally:
        writer.release()
    _write_csv(annotation_path, rows, CONTROLLED_ANNOTATION_FIELDS)
    return _decode_keyed_video(video_path, rows, config.sequence_id, config.frames, config.fps, config.width, config.height)


def _decode_keyed_video(
    video_path: Path,
    rows: list[dict[str, str]],
    sequence_id: str,
    frame_count: int,
    fps: int,
    width: int,
    height: int,
) -> tuple[list[np.ndarray], list[dict[str, str]]]:
    annotation_index = index_annotation_rows(rows, sequence_id, frame_count, fps)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not reopen controlled video: {video_path}")
    try:
        actual = (
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if actual != (frame_count, width, height):
            raise RuntimeError(f"controlled video metadata mismatch: {actual!r}")
        frames: list[np.ndarray] = []
        ordered_rows: list[dict[str, str]] = []
        for frame_id in range(frame_count):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"could not decode controlled frame {frame_id}")
            row = annotation_index[(sequence_id, frame_id)]
            if int(row["frame_id"]) != frame_id:
                raise ValueError(f"frame-key join mismatch at {(sequence_id, frame_id)!r}")
            frames.append(image)
            ordered_rows.append(row)
        return frames, ordered_rows
    finally:
        capture.release()


def _records_for_controlled(
    config: PixelIntrusionConfig, rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    indexed = index_annotation_rows(rows, config.sequence_id, config.frames, config.fps)
    return [
        make_frame_record(
            config.sequence_id,
            config.partition,
            frame_id,
            config.fps,
            indexed[(config.sequence_id, frame_id)],
            config.polygon_px,
            config.include_boundary,
            config.reference_states[frame_id],
        )
        for frame_id in range(config.frames)
    ]


def _records_for_dataset_sequence(
    sequence_id: str,
    d03: PixelIntrusionConfig,
    d01_config_path: Path,
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[str], SyntheticSequenceSpec, SyntheticSequenceConfig]:
    d01_config = load_sequence_config(d01_config_path)
    sequence = next(item for item in d01_config.sequences if item.sequence_id == sequence_id)
    replay = open_annotation_alignment_replay(sequence_id, d01_config_path, manifest_path)
    records: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []
    reference_states = _dataset_reference_states(sequence, d01_config, d03.polygon_px)
    try:
        for frame_id in range(d01_config.frames):
            image, row = replay.read_frame(frame_id)
            frames.append(image)
            records.append(
                make_frame_record(
                    sequence_id,
                    sequence.partition,
                    frame_id,
                    d01_config.fps,
                    row,
                    d03.polygon_px,
                    d03.include_boundary,
                    reference_states[frame_id],
                )
            )
    finally:
        replay.close()
    return records, frames, reference_states, sequence, d01_config


def _annotate_event_fields(
    records: list[dict[str, Any]],
    events_a: list[dict[str, Any]],
    events_b: list[dict[str, Any]],
    reference_events: list[dict[str, Any]],
) -> None:
    maps = []
    for events in (events_a, events_b, reference_events):
        mapping: dict[int, list[str]] = {}
        for event in events:
            mapping.setdefault(int(event["frame_id"]), []).append(str(event["kind"]))
        maps.append(mapping)
    for record in records:
        frame_id = int(record["frame_id"])
        record["events_a"] = ";".join(maps[0].get(frame_id, []))
        record["events_b"] = ";".join(maps[1].get(frame_id, []))
        record["reference_events"] = ";".join(maps[2].get(frame_id, []))


def _summarize_sequence(
    records: list[dict[str, Any]],
    reference_events: list[dict[str, Any]],
    fps: int,
) -> dict[str, Any]:
    events_a = derive_events(records, "state_a")
    events_b = derive_events(records, "state_b")
    _annotate_event_fields(records, events_a, events_b, reference_events)
    return {
        "sequence_id": records[0]["sequence_id"],
        "partition": records[0]["partition"],
        "frame_count": len(records),
        "fps": fps,
        "reference_events": reference_events,
        "A_unknown_as_outside": {
            "events": events_a,
            "score": score_events(events_a, reference_events),
            "unknown_segments_preserved": 0,
        },
        "B_unknown_preserved": {
            "events": events_b,
            "score": score_events(events_b, reference_events),
            "unknown_segments": group_unknown_segments(records, fps),
        },
        "frame_results": records,
    }


def _render_controlled_outputs(
    frames: list[np.ndarray],
    records: list[dict[str, Any]],
    config: PixelIntrusionConfig,
    sequence_result: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    video_path = output_dir / "pixel_intrusion_annotated.mp4"
    pane_paths: list[np.ndarray] = []
    output_size = (config.width + 310, config.height + 34 + 126)
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), float(config.fps), output_size
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not create annotated pixel-space intrusion workflow replay: {video_path}")
    try:
        for frame_id, (frame, record) in enumerate(zip(frames, records)):
            pane = render_d03_frame(
                frame,
                record,
                records,
                config.polygon_px,
                sequence_result["A_unknown_as_outside"]["events"],
                sequence_result["B_unknown_preserved"]["events"],
                sequence_result["reference_events"],
                config.include_boundary,
            )
            writer.write(pane)
            pane_paths.append(pane.copy())
    finally:
        writer.release()
    if pane_paths:
        # The contact sheet preserves all six frames, including both intrusion events.
        half = [cv2.resize(image, (480, 260), interpolation=cv2.INTER_AREA) for image in pane_paths]
        top = np.hstack(half[:3])
        bottom = np.hstack(half[3:6]) if len(half) > 3 else np.zeros_like(top)
        contact = np.vstack((top, bottom))
    else:
        contact = render_d03_frame(
            frames[0], records[0], records, config.polygon_px,
            sequence_result["A_unknown_as_outside"]["events"],
            sequence_result["B_unknown_preserved"]["events"],
            sequence_result["reference_events"], config.include_boundary,
        )
    png_path = output_dir / "pixel_intrusion_comparison.png"
    _write_png(png_path, contact)
    return video_path, png_path


def run_headless(
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_pixel_intrusion_config(config_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frames, rows = _write_controlled_fixture(config, output)
    controlled_records = _records_for_controlled(config, rows)
    manual_reference_events = _event_list_from_config(config.reference_events, config.fps)
    controlled_summary = _summarize_sequence(controlled_records, manual_reference_events, config.fps)

    # Process development first, then run the held-out evaluation sequence with the same frozen zone rule.
    d01_config = load_sequence_config(config.source_config)
    partition_results: list[dict[str, Any]] = []
    partition_records: list[dict[str, Any]] = []
    for sequence in sorted(d01_config.sequences, key=lambda item: (item.partition != "development", item.sequence_id)):
        records, _source_frames, reference_states, sequence_spec, sequence_config = _records_for_dataset_sequence(
            sequence.sequence_id, config, config.source_config, config.manifest_path
        )
        reference_event_pairs = derive_events(
            [
                {"sequence_id": sequence.sequence_id, "frame_id": frame_id,
                 "video_time_s": frame_id / sequence_config.fps, "reference_state": state}
                for frame_id, state in enumerate(reference_states)
            ],
            "reference_state",
        )
        sequence_summary = _summarize_sequence(records, reference_event_pairs, sequence_config.fps)
        sequence_summary["seed"] = sequence_spec.seed
        sequence_summary["reference_provenance"] = "analytical simulator trajectory and occlusion config; independent of annotation-to-pixel rule"
        partition_results.append(sequence_summary)
        partition_records.extend(records)

    all_rows = [*controlled_records, *partition_records]
    csv_path = output / "pixel_intrusion_frame_results.csv"
    _write_csv(csv_path, all_rows, CSV_FIELDS)
    demo_video, comparison_png = _render_controlled_outputs(
        frames, controlled_records, config, controlled_summary, output
    )
    summary = {
        "workflow": "pixel_intrusion",
        "source_type": "synthetic",
        "effective_config": {
            "config_path": str(Path(config_path).resolve()),
            "source_config": str(config.source_config),
            "manifest_path": str(config.manifest_path),
            "width": config.width,
            "height": config.height,
            "fps": config.fps,
            "polygon_px": [list(point) for point in config.polygon_px],
            "include_boundary": config.include_boundary,
            "join_key": ["sequence_id", "frame_id"],
            "footpoint": "((x1+x2)/2, y2) in original-frame xyxy pixels when support_visible is true",
        },
        "controlled_development": {
            **{key: value for key, value in controlled_summary.items() if key != "frame_results"},
            "seed": config.seed,
            "reference_states_source": "explicit manual fixture in configs/intrusion/pixel_baseline.yaml, separate from rule output",
            "reference_unknown_segments": [dict(segment) for segment in config.reference_unknown_segments],
            "frame_results": controlled_records,
        },
        "manifest_partition_runs": {
            "configuration_frozen_after_development": True,
            "results": [
                {key: value for key, value in result.items() if key != "frame_results"}
                for result in partition_results
            ],
        },
        "evidence": {
            "frame_results_csv": str(csv_path),
            "comparison_png": str(comparison_png),
            "annotated_video": str(demo_video),
            "controlled_source_video": str(output / "controlled_development.mp4"),
            "controlled_annotations": str(output / "controlled_development_annotations.csv"),
        },
    }
    json_path = output / "run_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"pixel-space intrusion workflow controlled replay: {len(controlled_records)}/{config.frames} frames at {config.fps} FPS")
    for mode in ("A_unknown_as_outside", "B_unknown_preserved"):
        result = controlled_summary[mode]
        events_text = _format_events(result["events"])
        score = result["score"]
        print(f"{mode}: events={events_text}; TP={score['tp']} FP={score['fp']} FN={score['fn']}")
    print(f"Reference events: {_format_events(manual_reference_events)}")
    print(f"UNKNOWN spans (B): {controlled_summary['B_unknown_preserved']['unknown_segments']}")
    for result in partition_results:
        b = result["B_unknown_preserved"]
        print(
            f"{result['partition']} {result['sequence_id']}: B events={_format_events(b['events'])}; "
            f"TP={b['score']['tp']} FP={b['score']['fp']} FN={b['score']['fn']}"
        )
    print(f"Frame results CSV: {csv_path}")
    print(f"Comparison PNG: {comparison_png}")
    print(f"Annotated replay: {demo_video}")
    print(f"Summary JSON: {json_path}")
    return summary


def _controlled_interactive_data(config: PixelIntrusionConfig, output_dir: Path):
    frames, rows = _write_controlled_fixture(config, output_dir)
    records = _records_for_controlled(config, rows)
    summary = _summarize_sequence(records, _event_list_from_config(config.reference_events, config.fps), config.fps)
    return frames, records, summary


def run_interactive(config_path: str | Path = DEFAULT_CONFIG, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> int:
    config_path = Path(config_path)
    output = Path(output_dir)
    config = load_pixel_intrusion_config(config_path)
    frames, records, summary = _controlled_interactive_data(config, output)
    frame_id = 0
    paused = False
    window_name = "MineSafe Vision | pixel-space intrusion workflow | Pixel intrusion"
    try:
        while True:
            pane = render_d03_frame(
                frames[frame_id], records[frame_id], records, config.polygon_px,
                summary["A_unknown_as_outside"]["events"],
                summary["B_unknown_preserved"]["events"],
                summary["reference_events"], config.include_boundary,
            )
            cv2.imshow(window_name, pane)
            key = cv2.waitKey(0 if paused else max(1, round(1000 / config.fps))) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("n"), ord("N"), ord(".")) and paused:
                frame_id = min(frame_id + 1, config.frames - 1)
            elif key in (ord("b"), ord("B")):
                config = PixelIntrusionConfig(**{**config.__dict__, "include_boundary": not config.include_boundary})
                frames, records, summary = _controlled_interactive_data(config, output)
                frame_id = 0
                paused = True
            elif key in (ord("r"), ord("R")):
                config = load_pixel_intrusion_config(config_path)
                frames, records, summary = _controlled_interactive_data(config, output)
                frame_id = 0
                paused = False
            elif not paused:
                if frame_id + 1 >= config.frames:
                    paused = True
                else:
                    frame_id += 1
    finally:
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--headless", action="store_true", help="export PNG, MP4, CSV, and JSON without a window")
    args = parser.parse_args(argv)
    if args.headless:
        run_headless(args.config, args.output_dir)
        return 0
    return run_interactive(args.config, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())

