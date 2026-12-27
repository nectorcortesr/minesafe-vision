"""Two-panel interactive Resize viewer and three-panel comparison image."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from minesafe.replay.config import ReplayConfig
from minesafe.geometry.resize_replay import ComparisonFrame
from minesafe.domain.models import Detection, ZoneStatus
from minesafe.geometry.image_transform import LetterboxTransform


class ResizeComparisonViewer:
    HEADER_HEIGHT = 48
    FOOTER_HEIGHT = 40

    def __init__(self, config: ReplayConfig, transform: LetterboxTransform) -> None:
        self.config = config
        self.transform = transform

    def render_pair(self, result: ComparisonFrame, fault_enabled: bool = False) -> np.ndarray:
        panels = [
            self._panel(result.frame_bgr.copy(), result, result.reference_status, "native"),
            self._transformed_panel(result, fault_enabled),
        ]
        return self._compose(panels)

    def render_triptych(self, result: ComparisonFrame) -> np.ndarray:
        panels = [
            self._panel(result.frame_bgr.copy(), result, result.reference_status, "native"),
            self._transformed_panel(result, False),
            self._transformed_panel(result, True),
        ]
        return self._compose(panels)

    def _panel(
        self,
        image: np.ndarray,
        result: ComparisonFrame,
        status: ZoneStatus,
        frame_mode: str,
        faulty: bool = False,
    ) -> tuple[np.ndarray, str, str, ZoneStatus]:
        if frame_mode == "native":
            vertices = self.config.vertices_px
            transform = None
            point = None if result.detection is None else result.detection.footpoint_px
            bbox = None if result.detection is None else result.detection.bbox_xyxy
            width, height = self.config.width, self.config.height
            scale, offset = 1.0, (0.0, 0.0)
        else:
            transform = self.transform
            image = transform.render_image(image)
            vertices = self.config.vertices_px if faulty else transform.forward_polygon(self.config.vertices_px)
            point = result.transformed_footpoint_px
            bbox = None if result.detection is None else self._transform_bbox(result.detection, transform)
            width, height = transform.canvas_size
            scale, offset = transform.scale, transform.offset_px
        self._draw_grid(image, transform)
        self._draw_zone(image, vertices)
        cv2.rectangle(image, (6, 6), (95, 24), (31, 94, 144), -1)
        cv2.putText(image, "SIMULATION", (10, 19), cv2.FONT_HERSHEY_DUPLEX, 0.34, (255, 235, 194), 1, cv2.LINE_AA)
        if bbox is not None and point is not None and result.detection is not None:
            self._draw_detection(image, result.detection, bbox, point)
        elif result.detection is None:
            cv2.putText(image, "DETECTION MISSING", (12, max(22, height - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (70, 210, 255), 1, cv2.LINE_AA)

        if frame_mode == "native":
            header = f"NATIVE {width}x{height} | F{result.frame_index:02d} | {result.video_time_s:.3f}s"
            mode_label = "REFERENCE" if result.detection is not None else "REFERENCE / NO DETECTION"
        else:
            header = f"LETTERBOX {width}x{height} | F{result.frame_index:02d} | {result.video_time_s:.3f}s"
            mode_label = "FAULT" if faulty else "CORRECTED"
        subtitle = f"S={scale:.3f} OFF=({offset[0]:.1f},{offset[1]:.1f})px | {mode_label}"
        return image, header, subtitle, status

    def _transformed_panel(self, result: ComparisonFrame, faulty: bool) -> tuple[np.ndarray, str, str, ZoneStatus]:
        status = result.defective_status if faulty else result.corrected_status
        return self._panel(
            result.frame_bgr.copy(),
            result,
            status,
            "transformed",
            faulty=faulty,
        )

    def _compose(self, panels: list[tuple[np.ndarray, str, str, ZoneStatus]]) -> np.ndarray:
        body_height = max(panel[0].shape[0] for panel in panels)
        total_width = sum(panel[0].shape[1] for panel in panels)
        output = np.full(
            (self.HEADER_HEIGHT + body_height + self.FOOTER_HEIGHT, total_width, 3),
            (19, 25, 28),
            dtype=np.uint8,
        )
        x_offset = 0
        for panel_image, title, subtitle, status in panels:
            width, height = panel_image.shape[1], panel_image.shape[0]
            title_scale = 0.42 if width >= 500 else 0.31
            subtitle_scale = 0.34 if width >= 500 else 0.27
            cv2.putText(output, title, (x_offset + 8, 18), cv2.FONT_HERSHEY_DUPLEX, title_scale, (229, 236, 229), 1, cv2.LINE_AA)
            cv2.putText(output, subtitle, (x_offset + 8, 39), cv2.FONT_HERSHEY_SIMPLEX, subtitle_scale, (164, 208, 201), 1, cv2.LINE_AA)
            body_y = self.HEADER_HEIGHT + (body_height - height) // 2
            output[body_y : body_y + height, x_offset : x_offset + width] = panel_image
            status_color = {
                ZoneStatus.INSIDE: (80, 120, 255),
                ZoneStatus.OUTSIDE: (124, 222, 163),
                ZoneStatus.UNKNOWN: (50, 205, 255),
            }[status]
            cv2.putText(output, f"STATE: {status.value}", (x_offset + 9, self.HEADER_HEIGHT + body_height + 25), cv2.FONT_HERSHEY_DUPLEX, 0.48, status_color, 1, cv2.LINE_AA)
            x_offset += width
        return output

    def _draw_grid(self, image: np.ndarray, transform: LetterboxTransform | None) -> None:
        if transform is None:
            source_width, source_height = self.config.width, self.config.height
            map_point = lambda point: (int(round(point[0])), int(round(point[1])))
        else:
            source_width, source_height = transform.source_size
            map_point = lambda point: tuple(int(round(value)) for value in transform.forward_point(point))
        grid_color = (100, 115, 118)
        for x in range(0, source_width + 1, 40):
            start, end = map_point((x, 0)), map_point((x, source_height))
            cv2.line(image, start, end, grid_color, 1, cv2.LINE_AA)
        for y in range(0, source_height + 1, 40):
            start, end = map_point((0, y)), map_point((source_width, y))
            cv2.line(image, start, end, grid_color, 1, cv2.LINE_AA)
        for x in range(0, source_width + 1, 100):
            point = map_point((x, source_height - 7))
            cv2.putText(image, str(x), point, cv2.FONT_HERSHEY_SIMPLEX, 0.30, (226, 230, 222), 1, cv2.LINE_AA)
        for y in range(0, source_height + 1, 100):
            point = map_point((4, y + 10 if y + 10 <= source_height else y - 4))
            cv2.putText(image, str(y), point, cv2.FONT_HERSHEY_SIMPLEX, 0.30, (226, 230, 222), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_zone(image: np.ndarray, vertices: Sequence[tuple[float, float]]) -> None:
        points = np.asarray([[int(round(x)), int(round(y))] for x, y in vertices], dtype=np.int32).reshape((-1, 1, 2))
        tint = image.copy()
        cv2.fillPoly(tint, [points], (12, 83, 196), lineType=cv2.LINE_AA)
        cv2.addWeighted(tint, 0.23, image, 0.77, 0, dst=image)
        cv2.polylines(image, [points], True, (45, 151, 246), 2, cv2.LINE_AA)
        label_x = max(4, int(round(min(x for x, _ in vertices))) + 4)
        label_y = max(18, int(round(min(y for _, y in vertices))) - 5)
        cv2.putText(image, "EXCLUSION ZONE", (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (117, 190, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _transform_bbox(detection: Detection, transform: LetterboxTransform) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = detection.bbox_xyxy
        corners = (
            transform.forward_point((x1, y1)),
            transform.forward_point((x2, y2)),
        )
        return (
            min(corners[0][0], corners[1][0]),
            min(corners[0][1], corners[1][1]),
            max(corners[0][0], corners[1][0]),
            max(corners[0][1], corners[1][1]),
        )

    @staticmethod
    def _draw_detection(
        image: np.ndarray,
        detection: Detection,
        bbox: tuple[float, float, float, float],
        point: tuple[float, float],
    ) -> None:
        x1, y1, x2, y2 = (int(round(value)) for value in bbox)
        px, py = (int(round(value)) for value in point)
        cv2.rectangle(image, (x1, y1), (x2, y2), (68, 220, 185), 2, cv2.LINE_AA)
        cv2.circle(image, (px, py), 5, (30, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(image, (px, py), 8, (19, 31, 33), 1, cv2.LINE_AA)
        cv2.putText(image, f"ID {detection.track_id} PERSON {detection.confidence:.2f}", (max(3, x1 - 5), max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (196, 255, 237), 1, cv2.LINE_AA)
        cv2.putText(image, f"({point[0]:.1f},{point[1]:.1f})", (min(image.shape[1] - 90, px + 7), min(image.shape[0] - 4, py + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (30, 245, 255), 1, cv2.LINE_AA)
