"""Deterministic Detection clip generation and simulator-side annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class ClipSpec:
    name: str
    background: str
    frames: int
    pedestrian_start_xy: tuple[int, int]
    pedestrian_step_xy: tuple[int, int]
    hidden_frames: frozenset[int]
    prop_kind: str
    prop_frames: frozenset[int]
    prop_box: Box


@dataclass(frozen=True)
class DetectionAnnotation:
    frame_index: int
    timestamp_s: float
    visible: bool
    pedestrian_box_xyxy: Box | None

    @property
    def footpoint_px(self) -> tuple[float, float] | None:
        if self.pedestrian_box_xyxy is None:
            return None
        x1, _, x2, y2 = self.pedestrian_box_xyxy
        return ((x1 + x2) / 2.0, float(y2))


@dataclass(frozen=True)
class SyntheticDetectionFrame:
    image_bgr: np.ndarray
    annotation: DetectionAnnotation
    distractor_box_xyxy: Box | None
    distractor_kind: str | None


@dataclass(frozen=True)
class SyntheticDetectionConfig:
    width: int
    height: int
    fps: int
    frames: int
    pedestrian_size_px: tuple[int, int]
    object_hsv: tuple[int, int, int]
    clips: dict[str, ClipSpec]


def load_synthetic_detection_config(path: str | Path) -> SyntheticDetectionConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    clip_specs: dict[str, ClipSpec] = {}
    for name in ("development", "reserved", "challenge"):
        raw = data.get("clips", {}).get(name, {})
        prop = raw.get("prop", {})
        clip_specs[name] = ClipSpec(
            name=name,
            background=str(raw.get("background", "underground")),
            frames=int(raw.get("frames", replay.get("frames", 12))),
            pedestrian_start_xy=tuple(int(value) for value in raw.get("pedestrian_start_xy", [80, 120])),
            pedestrian_step_xy=tuple(int(value) for value in raw.get("pedestrian_step_xy", [20, 0])),
            hidden_frames=frozenset(int(value) for value in raw.get("hidden_frames", [])),
            prop_kind=str(prop.get("kind", "barrier")),
            prop_frames=frozenset(int(value) for value in prop.get("frames", [])),
            prop_box=tuple(int(value) for value in prop.get("xyxy", [380, 240, 420, 255])),  # type: ignore[arg-type]
        )
    return SyntheticDetectionConfig(
        width=int(replay.get("width", 640)),
        height=int(replay.get("height", 360)),
        fps=int(replay.get("fps", 20)),
        frames=int(replay.get("frames", 12)),
        pedestrian_size_px=(20, 40),
        object_hsv=(22, 220, 235),
        clips=clip_specs,
    )


def _hsv_color_bgr(hsv: tuple[int, int, int]) -> tuple[int, int, int]:
    pixel = np.asarray([[hsv]], dtype=np.uint8)
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


class SyntheticDetectionClip:
    """Render raw synthetic frames and separate simulator annotations."""

    def __init__(self, config: SyntheticDetectionConfig, spec: ClipSpec) -> None:
        self.config = config
        self.spec = spec
        self.object_color_bgr = _hsv_color_bgr(config.object_hsv)

    def frame(self, frame_index: int) -> SyntheticDetectionFrame:
        if not 0 <= frame_index < self.spec.frames:
            raise IndexError(f"Frame {frame_index} is outside clip {self.spec.name}")
        image = self._background(frame_index)
        person_w, person_h = self.config.pedestrian_size_px
        person_x = self.spec.pedestrian_start_xy[0] + frame_index * self.spec.pedestrian_step_xy[0]
        person_y = self.spec.pedestrian_start_xy[1] + frame_index * self.spec.pedestrian_step_xy[1]
        person_box = (person_x, person_y, person_x + person_w, person_y + person_h)
        visible = frame_index not in self.spec.hidden_frames
        if visible:
            self._fill_box(image, person_box, self.object_color_bgr)
            self._draw_person_details(image, person_box)

        distractor = self.spec.prop_box if frame_index in self.spec.prop_frames else None
        if distractor is not None:
            self._fill_box(image, distractor, self.object_color_bgr)
            if self.spec.prop_kind == "barrier":
                self._draw_barrier_details(image, distractor)
            else:
                self._draw_decoy_details(image, distractor)

        annotation = DetectionAnnotation(
            frame_index=frame_index,
            timestamp_s=frame_index / self.config.fps,
            visible=visible,
            pedestrian_box_xyxy=person_box if visible else None,
        )
        return SyntheticDetectionFrame(image, annotation, distractor, self.spec.prop_kind if distractor else None)

    def _background(self, frame_index: int) -> np.ndarray:
        width, height = self.config.width, self.config.height
        image = np.zeros((height, width, 3), dtype=np.uint8)
        if self.spec.background == "open_pit":
            image[:] = (126, 148, 158)
            cv2.fillPoly(image, [np.asarray([[0, 160], [150, 95], [295, 150], [480, 85], [640, 145], [640, 235], [0, 240]], dtype=np.int32)], (72, 93, 104))
            cv2.fillPoly(image, [np.asarray([[0, 215], [220, 180], [420, 205], [640, 165], [640, 360], [0, 360]], dtype=np.int32)], (58, 68, 76))
            road_top = 204 + (frame_index % 3) * 2
        elif self.spec.background == "underground_clutter":
            image[:] = (42, 47, 52)
            cv2.fillPoly(image, [np.asarray([[0, 0], [640, 0], [575, 166], [65, 166]], dtype=np.int32)], (70, 77, 80))
            cv2.fillPoly(image, [np.asarray([[0, 206], [230, 154], [410, 154], [640, 208], [640, 360], [0, 360]], dtype=np.int32)], (78, 80, 77))
            road_top = 187 + (frame_index % 2) * 2
        else:
            image[:] = (47, 52, 57)
            cv2.fillPoly(image, [np.asarray([[0, 0], [640, 0], [555, 174], [85, 174]], dtype=np.int32)], (70, 75, 79))
            cv2.fillPoly(image, [np.asarray([[0, 209], [210, 163], [430, 163], [640, 209], [640, 360], [0, 360]], dtype=np.int32)], (85, 87, 84))
            road_top = 198 + (frame_index % 3) * 2

        cv2.fillPoly(image, [np.asarray([[0, road_top], [640, road_top - 5], [640, 360], [0, 360]], dtype=np.int32)], (67, 72, 75))
        for offset in range(-2, 3):
            x_top = 320 + offset * 22
            x_bottom = 320 + offset * 105
            cv2.line(image, (x_top, road_top), (x_bottom, height - 1), (111, 116, 115), 1, cv2.LINE_AA)
        cv2.line(image, (0, road_top + 31), (width - 1, road_top + 27), (95, 101, 101), 1, cv2.LINE_AA)

        # A low-contrast haul truck provides context without entering the target HSV range.
        truck_x = 464 + (frame_index % 3) * 2
        truck_y = road_top - 47
        cv2.rectangle(image, (truck_x, truck_y + 15), (truck_x + 76, truck_y + 40), (91, 102, 107), -1)
        cv2.rectangle(image, (truck_x + 43, truck_y), (truck_x + 65, truck_y + 18), (112, 119, 118), -1)
        cv2.circle(image, (truck_x + 16, truck_y + 42), 7, (35, 39, 41), -1, cv2.LINE_AA)
        cv2.circle(image, (truck_x + 61, truck_y + 42), 7, (35, 39, 41), -1, cv2.LINE_AA)

        cv2.putText(image, self.spec.name.upper(), (12, 28), cv2.FONT_HERSHEY_DUPLEX, 0.55, (224, 229, 226), 1, cv2.LINE_AA)
        cv2.rectangle(image, (width - 116, 8), (width - 8, 30), (100, 70, 30), -1)
        cv2.putText(image, "SIMULATION", (width - 110, 24), cv2.FONT_HERSHEY_DUPLEX, 0.38, (249, 243, 226), 1, cv2.LINE_AA)
        return image

    @staticmethod
    def _fill_box(image: np.ndarray, box: Box, color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = box
        image[y1:y2, x1:x2] = color

    @staticmethod
    def _draw_person_details(image: np.ndarray, box: Box) -> None:
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) // 2
        cv2.line(image, (center_x, y1 + 6), (center_x, y2 - 5), (20, 56, 71), 2, cv2.LINE_8)
        cv2.line(image, (center_x, y2 - 5), (x1 + 3, y2 - 1), (20, 56, 71), 2, cv2.LINE_8)
        cv2.line(image, (center_x, y2 - 5), (x2 - 3, y2 - 1), (20, 56, 71), 2, cv2.LINE_8)

    @staticmethod
    def _draw_barrier_details(image: np.ndarray, box: Box) -> None:
        x1, y1, x2, y2 = box
        cv2.line(image, (x1 + 5, y1 + 1), (x1 + 2, y2 - 1), (20, 56, 71), 1, cv2.LINE_8)
        cv2.line(image, (x2 - 6, y1 + 1), (x2 - 3, y2 - 1), (20, 56, 71), 1, cv2.LINE_8)

    @staticmethod
    def _draw_decoy_details(image: np.ndarray, box: Box) -> None:
        x1, y1, x2, y2 = box
        cv2.line(image, ((x1 + x2) // 2, y1 + 3), ((x1 + x2) // 2, y2 - 3), (20, 56, 71), 2, cv2.LINE_8)
