"""Synthetic crossing and occlusion scene source for Tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from minesafe.perception.synthetic_detections import Box


Point = tuple[float, float]


@dataclass(frozen=True)
class PersonReference:
    identity: str
    visible: bool
    bbox_xyxy: Box | None
    footpoint_px: Point | None


@dataclass(frozen=True)
class TrackingScenarioConfig:
    name: str
    start_points: dict[str, Point]
    velocities: dict[str, Point]
    turnaround_frame: int | None


@dataclass(frozen=True)
class TrackingConfig:
    width: int
    height: int
    fps: int
    frames: int
    bbox_width_px: int
    bbox_height_px: int
    first_hidden_frame: int
    last_hidden_frame: int
    max_missing_frames: int
    max_distance_px_per_frame: float
    reference_iou_threshold: float
    scenarios: dict[str, TrackingScenarioConfig]


@dataclass(frozen=True)
class SyntheticTrackingFrame:
    frame_index: int
    timestamp_s: float
    image_bgr: np.ndarray
    references: tuple[PersonReference, ...]


def load_tracking_config(path: str | Path) -> TrackingConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    occlusion = data.get("occlusion", {})
    tracker = data.get("tracker", {})
    evaluation = data.get("evaluation", {})
    scenarios: dict[str, TrackingScenarioConfig] = {}
    for name, raw in data.get("scenarios", {}).items():
        starts = {
            identity: (float(person["start_footpoint_px"][0]), float(person["start_footpoint_px"][1]))
            for identity, person in raw.items()
            if isinstance(person, dict)
        }
        velocities = {
            identity: (float(person["velocity_px_per_frame"][0]), float(person["velocity_px_per_frame"][1]))
            for identity, person in raw.items()
            if isinstance(person, dict)
        }
        turn = raw.get("turnaround_frame")
        scenarios[name] = TrackingScenarioConfig(
            name=name,
            start_points=starts,
            velocities=velocities,
            turnaround_frame=None if turn is None else int(turn),
        )
    config = TrackingConfig(
        width=int(replay.get("width", 640)),
        height=int(replay.get("height", 360)),
        fps=int(replay.get("fps", 20)),
        frames=int(replay.get("frames", 20)),
        bbox_width_px=int(replay.get("bbox_width_px", 20)),
        bbox_height_px=int(replay.get("bbox_height_px", 40)),
        first_hidden_frame=int(occlusion.get("first_hidden_frame", 9)),
        last_hidden_frame=int(occlusion.get("last_hidden_frame", 11)),
        max_missing_frames=int(tracker.get("max_missing_frames", 3)),
        max_distance_px_per_frame=float(tracker.get("max_distance_px_per_frame", 20.0)),
        reference_iou_threshold=float(evaluation.get("reference_iou_threshold", 0.5)),
        scenarios=scenarios,
    )
    if min(config.width, config.height, config.fps, config.frames, config.bbox_width_px, config.bbox_height_px) <= 0:
        raise ValueError("Tracking dimensions, frame rate, and box sizes must be positive")
    if config.first_hidden_frame < 0 or config.last_hidden_frame < config.first_hidden_frame:
        raise ValueError("Invalid Tracking occlusion frame interval")
    if config.max_missing_frames < 0 or config.max_distance_px_per_frame <= 0:
        raise ValueError("Invalid Tracking tracker lifecycle or motion gate")
    if not {"nominal", "turnaround"}.issubset(config.scenarios):
        raise ValueError("Tracking requires nominal and turnaround scenarios")
    return config


class SyntheticTrackingSource:
    """Render frames and private reference annotations for one Tracking scenario."""

    def __init__(self, config: TrackingConfig, scenario: TrackingScenarioConfig, object_color_bgr: tuple[int, int, int]) -> None:
        self.config = config
        self.scenario = scenario
        self.object_color_bgr = object_color_bgr

    def frame(self, frame_index: int) -> SyntheticTrackingFrame:
        if not 0 <= frame_index < self.config.frames:
            raise IndexError(f"Frame {frame_index} is outside the Tracking replay")
        image = self._background(frame_index)
        hidden = self.config.first_hidden_frame <= frame_index <= self.config.last_hidden_frame
        references: list[PersonReference] = []
        ordered_ids = sorted(self.scenario.start_points)
        for identity in ordered_ids:
            point = self.footpoint(identity, frame_index)
            box = self._box(point)
            visible = not hidden
            references.append(
                PersonReference(
                    identity=identity,
                    visible=visible,
                    bbox_xyxy=box if visible else None,
                    footpoint_px=point if visible else None,
                )
            )
            if visible:
                x1, y1, x2, y2 = box
                image[y1:y2, x1:x2] = self.object_color_bgr
                cv2.circle(image, (int(round(point[0])), y1 - 4), 5, (84, 105, 111), -1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{self.scenario.name.upper()} | FRAME {frame_index:02d} | t={frame_index / self.config.fps:.2f}s",
            (12, 25),
            cv2.FONT_HERSHEY_DUPLEX,
            0.48,
            (229, 233, 228),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (self.config.width - 116, 8), (self.config.width - 8, 30), (100, 70, 30), -1)
        cv2.putText(image, "SIMULATION", (self.config.width - 110, 24), cv2.FONT_HERSHEY_DUPLEX, 0.38, (249, 243, 226), 1, cv2.LINE_AA)
        if hidden:
            cv2.putText(image, "PEDESTRIANS OCCLUDED BY HAUL TRUCK", (150, 83), cv2.FONT_HERSHEY_DUPLEX, 0.49, (111, 212, 245), 1, cv2.LINE_AA)
        return SyntheticTrackingFrame(frame_index, frame_index / self.config.fps, image, tuple(references))

    def footpoint(self, identity: str, frame_index: int) -> Point:
        x0, y = self.scenario.start_points[identity]
        vx, vy = self.scenario.velocities[identity]
        turn = self.scenario.turnaround_frame
        if turn is not None and frame_index > turn:
            turn_x = x0 + vx * turn
            turn_y = y + vy * turn
            elapsed = frame_index - turn
            return turn_x - vx * elapsed, turn_y - vy * elapsed
        return x0 + vx * frame_index, y + vy * frame_index

    def _box(self, footpoint: Point) -> Box:
        x, y = footpoint
        half_width = self.config.bbox_width_px / 2.0
        return (
            int(round(x - half_width)),
            int(round(y - self.config.bbox_height_px)),
            int(round(x + half_width)),
            int(round(y)),
        )

    def _background(self, frame_index: int) -> np.ndarray:
        width, height = self.config.width, self.config.height
        image = np.full((height, width, 3), (112, 137, 147), dtype=np.uint8)
        cv2.fillPoly(image, [np.asarray([[0, 140], [145, 80], [305, 132], [485, 76], [640, 134], [640, 245], [0, 245]], dtype=np.int32)], (76, 94, 102))
        cv2.fillPoly(image, [np.asarray([[0, 220], [225, 166], [420, 166], [640, 220], [640, 360], [0, 360]], dtype=np.int32)], (62, 69, 73))
        road_y = 202 + frame_index % 3
        cv2.fillPoly(image, [np.asarray([[0, road_y], [640, road_y - 2], [640, 360], [0, 360]], dtype=np.int32)], (74, 78, 80))
        for offset in range(-2, 3):
            cv2.line(image, (320 + 24 * offset, road_y), (320 + 112 * offset, 359), (116, 120, 119), 1, cv2.LINE_AA)
        cv2.line(image, (0, road_y + 28), (639, road_y + 23), (102, 108, 108), 1, cv2.LINE_AA)

        # The haul truck crosses the pedestrian path. The simulator omits both
        # pedestrian pixels during the configured occlusion interval.
        truck_x = 126 + min(frame_index, 12) * 2
        truck_y = 111
        cv2.rectangle(image, (truck_x, truck_y + 27), (truck_x + 158, truck_y + 99), (81, 99, 105), -1)
        cv2.rectangle(image, (truck_x + 42, truck_y), (truck_x + 120, truck_y + 42), (105, 118, 119), -1)
        cv2.rectangle(image, (truck_x + 95, truck_y + 7), (truck_x + 113, truck_y + 32), (137, 148, 145), -1)
        for wheel_x in (truck_x + 35, truck_x + 125):
            cv2.circle(image, (wheel_x, truck_y + 102), 17, (31, 35, 37), -1, cv2.LINE_AA)
            cv2.circle(image, (wheel_x, truck_y + 102), 7, (107, 113, 112), -1, cv2.LINE_AA)
        cv2.putText(image, "TRUCK", (truck_x + 111, truck_y + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (225, 228, 222), 1, cv2.LINE_AA)
        return image
