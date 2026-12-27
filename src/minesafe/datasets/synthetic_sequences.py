"""Deterministic annotation alignment video and simulator-reference generation."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from minesafe.replay.frame_source import SyntheticMineFrameSource


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "intrusion" / "synthetic_sequences.yaml"
ANNOTATION_FIELDS = (
    "sequence_id",
    "scenario_id",
    "partition",
    "seed",
    "frame_id",
    "timestamp_s",
    "object_id",
    "class_id",
    "visibility",
    "bbox_x1_px",
    "bbox_y1_px",
    "bbox_x2_px",
    "bbox_y2_px",
)


@dataclass(frozen=True)
class SyntheticSequenceSpec:
    clip_id: str
    sequence_id: str
    session_id: str
    scenario_id: str
    partition: str
    seed: int
    start_x_px: int
    step_x_px: int
    foot_y_px: int
    occluded_frames: frozenset[int]
    video_path: str
    annotation_path: str


@dataclass(frozen=True)
class SyntheticSequenceConfig:
    width: int
    height: int
    fps: int
    frames: int
    polygon_px: tuple[tuple[int, int], ...]
    sequences: tuple[SyntheticSequenceSpec, ...]


def load_sequence_config(path: str | Path = DEFAULT_CONFIG) -> SyntheticSequenceConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        document: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = document.get("replay", {})
    config = SyntheticSequenceConfig(
        width=int(replay.get("width", 640)),
        height=int(replay.get("height", 360)),
        fps=int(replay.get("fps", 20)),
        frames=int(replay.get("frames", 60)),
        polygon_px=tuple(tuple(int(v) for v in point) for point in replay.get("polygon_px", [])),
        sequences=tuple(
            SyntheticSequenceSpec(
                clip_id=str(item["clip_id"]),
                sequence_id=str(item["sequence_id"]),
                session_id=str(item["session_id"]),
                scenario_id=str(item["scenario_id"]),
                partition=str(item["partition"]),
                seed=int(item["seed"]),
                start_x_px=int(item["start_x_px"]),
                step_x_px=int(item["step_x_px"]),
                foot_y_px=int(item["foot_y_px"]),
                occluded_frames=frozenset(int(v) for v in item.get("occluded_frames", [])),
                video_path=str(item["video_path"]),
                annotation_path=str(item["annotation_path"]),
            )
            for item in document.get("sequences", [])
        ),
    )
    if config.width <= 0 or config.height <= 0 or config.fps <= 0 or config.frames <= 0:
        raise ValueError("annotation alignment replay dimensions, FPS, and frame count must be positive")
    if len(config.polygon_px) < 3:
        raise ValueError("annotation alignment zone polygon needs at least three vertices")
    if not config.sequences:
        raise ValueError("annotation alignment config must declare at least one sequence")
    for sequence in config.sequences:
        if sequence.partition not in {"development", "evaluation"}:
            raise ValueError(f"Invalid split for sequence {sequence.sequence_id}: {sequence.partition}")
        if sequence.start_x_px < 12 or sequence.step_x_px <= 0:
            raise ValueError(f"Invalid pedestrian trajectory for sequence {sequence.sequence_id}")
        if any(frame < 0 or frame >= config.frames for frame in sequence.occluded_frames):
            raise ValueError(f"Occlusion frame is outside sequence {sequence.sequence_id}")
    return config


def _draw_seeded_scene_details(image: np.ndarray, seed: int) -> None:
    """Add fixed camera-scene clutter; it never overlaps the pedestrian path."""
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(9):
        x = int(rng.integers(12, 175))
        y = int(rng.integers(292, 350))
        radius = int(rng.integers(2, 6))
        color = (int(rng.integers(78, 116)), int(rng.integers(79, 111)), int(rng.integers(75, 103)))
        cv2.ellipse(image, (x, y), (radius + 2, radius), int(rng.integers(-25, 25)), 0, 360, color, -1, cv2.LINE_AA)


def render_m1_frame(
    frame_index: int,
    config: SyntheticSequenceConfig,
    sequence: SyntheticSequenceSpec,
    source: SyntheticMineFrameSource | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one fixed-camera frame and its independent simulator reference."""
    if frame_index < 0 or frame_index >= config.frames:
        raise IndexError(f"Frame {frame_index} is outside {sequence.sequence_id}")
    frame_source = source or SyntheticMineFrameSource(config.width, config.height)
    foot_x = sequence.start_x_px + sequence.step_x_px * frame_index
    foot_y = sequence.foot_y_px
    image = frame_source.read(frame_index, (foot_x, foot_y))
    _draw_seeded_scene_details(image, sequence.seed)

    visible = frame_index not in sequence.occluded_frames
    if not visible:
        # A foreground equipment screen covers the simulated pedestrian. The
        # reference has no box because the image provides no visible evidence.
        cv2.fillPoly(
            image,
            [np.asarray(
                [[foot_x - 28, foot_y - 57], [foot_x + 25, foot_y - 53],
                 [foot_x + 31, foot_y + 7], [foot_x - 25, foot_y + 10]],
                dtype=np.int32,
            )],
            (69, 78, 82),
        )
        cv2.line(image, (foot_x - 22, foot_y - 39), (foot_x + 21, foot_y - 32), (119, 127, 127), 2, cv2.LINE_AA)
        cv2.putText(image, "OCCLUSION", (foot_x - 27, foot_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (214, 218, 211), 1, cv2.LINE_AA)

    cv2.putText(image, f"{sequence.sequence_id}  |  SIMULATION", (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.44, (242, 239, 223), 1, cv2.LINE_AA)
    if visible:
        box = (foot_x - 12, foot_y - 48, foot_x + 12, foot_y)
        coordinates: tuple[int | str, ...] = box
        visibility = "VISIBLE"
    else:
        coordinates = ("", "", "", "")
        visibility = "NOT_OBSERVED"
    annotation = {
        "sequence_id": sequence.sequence_id,
        "scenario_id": sequence.scenario_id,
        "partition": sequence.partition,
        "seed": sequence.seed,
        "frame_id": frame_index,
        "timestamp_s": f"{frame_index / config.fps:.3f}",
        "object_id": "pedestrian-01",
        "class_id": "pedestrian",
        "visibility": visibility,
        "bbox_x1_px": coordinates[0],
        "bbox_y1_px": coordinates[1],
        "bbox_x2_px": coordinates[2],
        "bbox_y2_px": coordinates[3],
    }
    return image, annotation


def generate_sequence_assets(
    config: SyntheticSequenceConfig,
    sequence: SyntheticSequenceSpec,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Write a local MP4 and its separate frame-keyed annotation CSV."""
    root = Path(project_root)
    video_path = Path(sequence.video_path)
    annotation_path = Path(sequence.annotation_path)
    if not video_path.is_absolute():
        video_path = root / video_path
    if not annotation_path.is_absolute():
        annotation_path = root / annotation_path
    video_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), float(config.fps), (config.width, config.height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not create video: {video_path}")
    source = SyntheticMineFrameSource(config.width, config.height)
    annotations: list[dict[str, Any]] = []
    try:
        for frame_index in range(config.frames):
            frame, annotation = render_m1_frame(frame_index, config, sequence, source)
            writer.write(frame)
            annotations.append(annotation)
    finally:
        writer.release()

    with annotation_path.open("w", encoding="utf-8", newline="") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=ANNOTATION_FIELDS)
        writer_csv.writeheader()
        writer_csv.writerows(annotations)
    return {
        "sequence_id": sequence.sequence_id,
        "seed": sequence.seed,
        "frames_written": len(annotations),
        "visible_frames": sum(row["visibility"] == "VISIBLE" for row in annotations),
        "not_observed_frames": sum(row["visibility"] == "NOT_OBSERVED" for row in annotations),
        "video_path": str(video_path),
        "annotation_path": str(annotation_path),
    }
