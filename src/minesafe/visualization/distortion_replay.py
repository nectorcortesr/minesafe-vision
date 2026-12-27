"""Three-panel Distortion visualization with a frame-synchronized state timeline."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from minesafe.camera.distortion import RadialDistortionModel
from minesafe.camera.distortion_replay import DistortionConfig, DistortionFrame
from minesafe.domain.models import ZoneStatus


class DistortionReplayViewer:
    HEADER_HEIGHT = 42
    IMAGE_HEIGHT = 360
    PANEL_FOOTER = 32
    TIMELINE_HEIGHT = 118

    def __init__(self, config: DistortionConfig, camera: RadialDistortionModel) -> None:
        self.config = config
        self.camera = camera

    @property
    def width(self) -> int:
        return self.config.width * 3

    def render(self, current: DistortionFrame, history: Sequence[DistortionFrame]) -> np.ndarray:
        panels = [
            self._draw_ideal_panel(current),
            self._draw_distorted_panel(current),
            self._draw_corrected_panel(current),
        ]
        canvas = self._compose_panels(panels)
        self._draw_timeline(canvas, history)
        return canvas

    def render_evidence_sheet(self, frames: Sequence[DistortionFrame], history: Sequence[DistortionFrame]) -> np.ndarray:
        rows = [self._compose_panels([
            self._draw_ideal_panel(frame),
            self._draw_distorted_panel(frame),
            self._draw_corrected_panel(frame),
        ]) for frame in frames]
        sheet = np.vstack(rows)
        timeline = np.full((self.TIMELINE_HEIGHT, self.width, 3), (20, 26, 29), dtype=np.uint8)
        self._draw_timeline(timeline, history, y_offset=0)
        return np.vstack((sheet, timeline))

    def _compose_panels(self, panels: list[tuple[np.ndarray, str, str, ZoneStatus]]) -> np.ndarray:
        h = self.HEADER_HEIGHT + self.config.height + self.PANEL_FOOTER
        canvas = np.full((h, self.width, 3), (20, 26, 29), dtype=np.uint8)
        for index, (image, title, detail, status) in enumerate(panels):
            x = index * self.config.width
            cv2.putText(canvas, title, (x + 10, 17), cv2.FONT_HERSHEY_DUPLEX, 0.48, (234, 239, 232), 1, cv2.LINE_AA)
            cv2.putText(canvas, detail, (x + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (166, 212, 202), 1, cv2.LINE_AA)
            canvas[self.HEADER_HEIGHT : self.HEADER_HEIGHT + self.config.height, x : x + self.config.width] = image
            color = {
                ZoneStatus.INSIDE: (102, 222, 157),
                ZoneStatus.OUTSIDE: (76, 117, 255),
                ZoneStatus.UNKNOWN: (65, 208, 255),
            }[status]
            cv2.putText(canvas, f"STATE: {status.value}", (x + 10, h - 9), cv2.FONT_HERSHEY_DUPLEX, 0.46, color, 1, cv2.LINE_AA)
        return canvas

    def _draw_ideal_panel(self, current: DistortionFrame) -> tuple[np.ndarray, str, str, ZoneStatus]:
        image = np.asarray(current.ideal_bgr).copy()
        self._draw_grid(image, distorted=False)
        self._draw_zone(image, self.config.vertices_px)
        self._draw_point(image, current.ideal_point_px, "IDEAL FOOT", (42, 240, 235))
        self._draw_simulation_label(image)
        return image, "IDEAL REFERENCE", self._frame_detail(current, "x=ideal"), current.ideal_status

    def _draw_distorted_panel(self, current: DistortionFrame) -> tuple[np.ndarray, str, str, ZoneStatus]:
        image = np.asarray(current.distorted_bgr).copy()
        self._draw_grid(image, distorted=True)
        # This unwarped ideal polygon is deliberate: the baseline mismatches frames.
        self._draw_zone(image, self.config.vertices_px)
        self._draw_point(image, current.distorted_point_px, "DISTORTED FOOT", (41, 181, 255))
        self._draw_simulation_label(image)
        return image, "DISTORTED / BAD BASELINE", self._frame_detail(current, f"point error={current.distortion_error_px:.2f}px; ideal zone"), current.baseline_status

    def _draw_corrected_panel(self, current: DistortionFrame) -> tuple[np.ndarray, str, str, ZoneStatus]:
        image = np.asarray(current.corrected_bgr).copy()
        self._draw_grid(image, distorted=False)
        self._draw_zone(image, self.config.vertices_px)
        self._draw_point(image, current.correction.point_px, "CORRECTED FOOT", (91, 242, 190))
        self._draw_simulation_label(image)
        detail = self._frame_detail(current, f"error={current.corrected_error_px:.3f}px")
        return image, "UNDISTORTED / CORRECTED", detail, current.corrected_status

    def _frame_detail(self, current: DistortionFrame, extra: str) -> str:
        return f"FRAME {current.frame_index:02d} | t={current.video_time_s:.2f}s | k1={self.config.k1:.2f} | {extra}"

    @staticmethod
    def _draw_simulation_label(image: np.ndarray) -> None:
        cv2.rectangle(image, (6, 6), (101, 25), (31, 94, 144), -1)
        cv2.putText(image, "SIMULATION", (10, 20), cv2.FONT_HERSHEY_DUPLEX, 0.36, (255, 235, 194), 1, cv2.LINE_AA)

    def _draw_grid(self, image: np.ndarray, distorted: bool) -> None:
        color = (106, 119, 119)
        width, height = self.config.width, self.config.height
        if distorted:
            for x in range(0, width + 1, 40):
                points = [self._draw_point_px((float(x), float(y))) for y in range(0, height + 1, 4)]
                cv2.polylines(image, [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))], False, color, 1, cv2.LINE_AA)
            for y in range(0, height + 1, 40):
                points = [self._draw_point_px((float(x), float(y))) for x in range(0, width + 1, 4)]
                cv2.polylines(image, [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))], False, color, 1, cv2.LINE_AA)
            for x in range(0, width + 1, 100):
                point = self._draw_point_px((float(x), float(height - 8)))
                cv2.putText(image, str(x), point, cv2.FONT_HERSHEY_SIMPLEX, 0.31, (228, 232, 224), 1, cv2.LINE_AA)
        else:
            for x in range(0, width + 1, 40):
                cv2.line(image, (x, 0), (x, height - 1), color, 1, cv2.LINE_AA)
            for y in range(0, height + 1, 40):
                cv2.line(image, (0, y), (width - 1, y), color, 1, cv2.LINE_AA)
            for x in range(0, width + 1, 100):
                cv2.putText(image, str(x), (min(x + 3, width - 30), height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (228, 232, 224), 1, cv2.LINE_AA)
            for y in range(0, height + 1, 100):
                cv2.putText(image, str(y), (4, min(y + 12, height - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (228, 232, 224), 1, cv2.LINE_AA)

    def _draw_point_px(self, point: tuple[float, float]) -> tuple[int, int]:
        distorted = self.camera.distort_point(point)
        return int(round(distorted[0])), int(round(distorted[1]))

    @staticmethod
    def _draw_zone(image: np.ndarray, vertices: Sequence[tuple[float, float]]) -> None:
        contour = np.asarray([[int(round(x)), int(round(y))] for x, y in vertices], dtype=np.int32).reshape((-1, 1, 2))
        tint = image.copy()
        cv2.fillPoly(tint, [contour], (10, 78, 177), lineType=cv2.LINE_AA)
        cv2.addWeighted(tint, 0.2, image, 0.8, 0, dst=image)
        cv2.polylines(image, [contour], True, (42, 146, 245), 2, cv2.LINE_AA)
        cv2.putText(image, "IDEAL EXCLUSION ZONE", (int(vertices[0][0]) + 3, int(vertices[0][1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (139, 199, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_point(image: np.ndarray, point: tuple[float, float], label: str, color: tuple[int, int, int]) -> None:
        x, y = (int(round(value)) for value in point)
        cv2.circle(image, (x, y), 6, color, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 10, (16, 25, 29), 1, cv2.LINE_AA)
        cv2.putText(image, f"ID 1 {label}", (max(4, x - 18), max(35, y - 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (242, 249, 235), 1, cv2.LINE_AA)
        cv2.putText(image, f"({point[0]:.1f},{point[1]:.1f}) px", (min(image.shape[1] - 110, x + 8), min(image.shape[0] - 4, y + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)

    def _draw_timeline(self, canvas: np.ndarray, history: Sequence[DistortionFrame], y_offset: int | None = None) -> None:
        if y_offset is None:
            y_offset = self.HEADER_HEIGHT + self.config.height + self.PANEL_FOOTER
        area = canvas[y_offset : y_offset + self.TIMELINE_HEIGHT]
        cv2.putText(area, "STATE BY FRAME  |  20 FPS  |  each cell = 1 frame / 0.05 s", (12, 18), cv2.FONT_HERSHEY_DUPLEX, 0.47, (231, 237, 228), 1, cv2.LINE_AA)
        labels = (
            ("IDEAL", "ideal_status"),
            ("BAD BASELINE", "baseline_status"),
            ("CORRECTED", "corrected_status"),
        )
        x0, cell_w, cell_gap, track_y = 280, 31, 4, 30
        status_colors = {
            ZoneStatus.INSIDE: (87, 188, 119),
            ZoneStatus.OUTSIDE: (64, 84, 216),
            ZoneStatus.UNKNOWN: (35, 178, 232),
        }
        for row, (label, attribute) in enumerate(labels):
            y = track_y + row * 24
            cv2.putText(area, label, (12, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 220, 213), 1, cv2.LINE_AA)
            first = _timeline_first_outside(history, attribute)
            first_label = "none" if first is None else f"F{first:02d} / {first / self.config.fps:.2f}s"
            cv2.putText(area, f"first OUT {first_label}", (130, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (173, 189, 182), 1, cv2.LINE_AA)
            for frame in history:
                x = x0 + frame.frame_index * (cell_w + cell_gap)
                state = getattr(frame, attribute)
                cv2.rectangle(area, (x, y), (x + cell_w - 2, y + 14), status_colors[state], -1)
                if frame.frame_index % 5 == 0:
                    cv2.putText(area, str(frame.frame_index), (x + 5, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (246, 246, 237), 1, cv2.LINE_AA)
        cv2.putText(area, "GREEN = INSIDE    RED = OUTSIDE", (self.width - 360, self.TIMELINE_HEIGHT - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (174, 191, 184), 1, cv2.LINE_AA)


def _timeline_first_outside(history: Sequence[DistortionFrame], attribute: str) -> int | None:
    return next((frame.frame_index for frame in history if getattr(frame, attribute) is ZoneStatus.OUTSIDE), None)
