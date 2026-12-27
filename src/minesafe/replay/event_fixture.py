"""Deterministic state-stream benchmark and synthetic Event scene source."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from minesafe.evaluation.zone_states import ZoneState


@dataclass(frozen=True)
class ReferenceEvent:
    event_id: str
    start_frame: int
    end_frame: int

    def __post_init__(self) -> None:
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("Reference event intervals must be non-empty [start, end) intervals")


@dataclass(frozen=True)
class FrameInterval:
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class EventConfig:
    frames: int
    fps: int
    references: tuple[ReferenceEvent, ...]
    not_observed: tuple[FrameInterval, ...]
    rule_inside_intervals: tuple[FrameInterval, ...]
    rule_not_observed: tuple[FrameInterval, ...]
    false_inside_frames: tuple[int, ...]
    confirmation_frames: tuple[int, ...]
    temporal_iou_threshold: float
    clip_margin_frames: int


def load_event_config(path: str | Path) -> EventConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    events = data.get("events", {})
    rule_input = data.get("rule_input", {})
    demo = data.get("demo", {})
    config = EventConfig(
        frames=int(replay.get("frames", 60)),
        fps=int(replay.get("fps", 20)),
        references=tuple(
            ReferenceEvent(str(item["id"]), int(item["start_frame"]), int(item["end_frame"]))
            for item in events.get("references", [])
        ),
        not_observed=tuple(
            FrameInterval(int(item["start_frame"]), int(item["end_frame"]))
            for item in events.get("not_observed", [])
        ),
        rule_inside_intervals=tuple(
            FrameInterval(int(item[0]), int(item[1])) for item in rule_input.get("inside_intervals", [])
        ),
        rule_not_observed=tuple(
            FrameInterval(int(item[0]), int(item[1])) for item in rule_input.get("not_observed", [])
        ),
        false_inside_frames=tuple(int(value) for value in events.get("false_inside_frames", [])),
        confirmation_frames=tuple(int(value) for value in events.get("confirmation_frames", [1, 2, 3])),
        temporal_iou_threshold=float(events.get("temporal_iou_threshold", 0.50)),
        clip_margin_frames=int(demo.get("clip_margin_frames", 2)),
    )
    if config.frames <= 0 or config.fps <= 0:
        raise ValueError("Event replay frames and fps must be positive")
    if not config.references or not config.confirmation_frames or min(config.confirmation_frames) <= 0:
        raise ValueError("Event requires reference events and positive confirmation lengths")
    if not 0.0 <= config.temporal_iou_threshold <= 1.0:
        raise ValueError("Event temporal IoU threshold must be in [0, 1]")
    if config.clip_margin_frames < 0:
        raise ValueError("Event clip margin must be non-negative")
    for event in config.references:
        if event.end_frame > config.frames:
            raise ValueError("Reference event exceeds replay duration")
    for interval in config.not_observed:
        if interval.start_frame < 0 or interval.end_frame > config.frames or interval.end_frame <= interval.start_frame:
            raise ValueError("Invalid Event not-observed interval")
    for interval in (*config.rule_inside_intervals, *config.rule_not_observed):
        if interval.start_frame < 0 or interval.end_frame > config.frames or interval.end_frame <= interval.start_frame:
            raise ValueError("Invalid Event rule-input interval")
    if any(index < 0 or index >= config.frames for index in config.false_inside_frames):
        raise ValueError("False INSIDE frame is outside replay")
    if any(index < 0 or index >= config.frames for index in config.confirmation_frames):
        raise ValueError("Confirmation lengths must be no greater than replay frames")
    return config


def build_reference_states(config: EventConfig) -> list[ZoneState]:
    """Simulator-only annotation; it is never passed to the alert detector."""
    states = [ZoneState.OUTSIDE] * config.frames
    for interval in config.not_observed:
        for frame in range(interval.start_frame, interval.end_frame):
            states[frame] = ZoneState.NOT_OBSERVED
    for event in config.references:
        for frame in range(event.start_frame, event.end_frame):
            states[frame] = ZoneState.INSIDE
    return states


def build_rule_input(config: EventConfig) -> list[ZoneState]:
    """Input to the temporal alert rule, deliberately separate from reference."""
    states = [ZoneState.OUTSIDE] * config.frames
    for interval in config.rule_inside_intervals:
        for frame in range(interval.start_frame, interval.end_frame):
            states[frame] = ZoneState.INSIDE
    for frame in config.false_inside_frames:
        states[frame] = ZoneState.INSIDE
    for interval in config.rule_not_observed:
        for frame in range(interval.start_frame, interval.end_frame):
            states[frame] = ZoneState.NOT_OBSERVED
    return states


class EventReplayFixture:
    """Small mine-road render driven only by the simulator reference timeline."""

    WIDTH = 640
    HEIGHT = 360

    def __init__(self, config: EventConfig) -> None:
        self.config = config
        self.reference_states = build_reference_states(config)

    def render(self, frame_index: int) -> np.ndarray:
        """Render the Event viewer frame with its fixed grid and zone layer."""
        return self._render_scene(frame_index, include_fixed_overlay=True)

    def render_input(self, frame_index: int) -> np.ndarray:
        """Return the same synthetic camera frame before grid/zone composition."""
        return self._render_scene(frame_index, include_fixed_overlay=False)

    def _render_scene(self, frame_index: int, include_fixed_overlay: bool) -> np.ndarray:
        if not 0 <= frame_index < self.config.frames:
            raise IndexError("Event frame index is outside replay")
        image = np.full((self.HEIGHT, self.WIDTH, 3), (112, 137, 147), dtype=np.uint8)
        cv2.fillPoly(image, [np.asarray([[0, 150], [170, 82], [335, 130], [500, 73], [640, 136], [640, 256], [0, 256]], np.int32)], (75, 93, 100))
        cv2.fillPoly(image, [np.asarray([[0, 226], [226, 166], [421, 166], [640, 226], [640, 360], [0, 360]], np.int32)], (60, 67, 71))
        cv2.fillPoly(image, [np.asarray([[0, 222], [640, 219], [640, 360], [0, 360]], np.int32)], (72, 77, 79))
        if include_fixed_overlay:
            for offset in range(-2, 3):
                cv2.line(image, (320 + 25 * offset, 220), (320 + 112 * offset, 359), (115, 119, 117), 1, cv2.LINE_AA)
            cv2.line(image, (0, 280), (639, 274), (105, 110, 109), 1, cv2.LINE_AA)
            cv2.rectangle(image, (200, 150), (260, 260), (22, 43, 45), 2)
            cv2.putText(image, "EXCLUSION ZONE", (198, 141), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (96, 111, 246), 1, cv2.LINE_AA)
        visible_crossing = self.reference_states[frame_index] == ZoneState.INSIDE
        not_observed = self.reference_states[frame_index] == ZoneState.NOT_OBSERVED
        if visible_crossing:
            if 10 <= frame_index < 18:
                foot_x = 200 + 8 * (frame_index - 10)
            else:
                foot_x = 252 + 8 * (frame_index - 32)
            cv2.rectangle(image, (foot_x - 9, 185), (foot_x + 9, 219), (209, 167, 79), -1)
            cv2.circle(image, (foot_x, 219), 3, (74, 226, 118), -1, cv2.LINE_AA)
            cv2.putText(image, "P1", (foot_x - 10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 239, 223), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(image, (343, 185), (361, 219), (209, 167, 79), -1)
            cv2.circle(image, (352, 219), 3, (74, 226, 118), -1, cv2.LINE_AA)
            cv2.putText(image, "P1", (342, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 239, 223), 1, cv2.LINE_AA)

        # Context haul truck is always visible at the road edge; during the
        # unobserved interval it deliberately occludes the pedestrian path.
        truck_x = 414 if not not_observed else 245
        truck_y = 163 if not not_observed else 139
        truck_color = (82, 99, 104)
        cv2.rectangle(image, (truck_x, truck_y + 28), (truck_x + 148, truck_y + 88), truck_color, -1)
        cv2.rectangle(image, (truck_x + 37, truck_y), (truck_x + 111, truck_y + 37), (104, 117, 118), -1)
        for wheel_x in (truck_x + 32, truck_x + 116):
            cv2.circle(image, (wheel_x, truck_y + 89), 15, (31, 34, 35), -1, cv2.LINE_AA)
            cv2.circle(image, (wheel_x, truck_y + 89), 6, (115, 120, 117), -1, cv2.LINE_AA)
        if not_observed:
            cv2.putText(image, "OCCLUDED | NOT OBSERVED", (211, 128), cv2.FONT_HERSHEY_DUPLEX, 0.48, (119, 220, 244), 1, cv2.LINE_AA)

        cv2.putText(image, f"Event EVENT REPLAY  |  FRAME {frame_index:02d}  |  t={frame_index/self.config.fps:.2f}s", (12, 26), cv2.FONT_HERSHEY_DUPLEX, 0.52, (238, 239, 226), 1, cv2.LINE_AA)
        cv2.rectangle(image, (520, 8), (632, 31), (93, 70, 43), -1)
        cv2.putText(image, "SIMULATION", (526, 24), cv2.FONT_HERSHEY_DUPLEX, 0.38, (249, 243, 226), 1, cv2.LINE_AA)
        return image
