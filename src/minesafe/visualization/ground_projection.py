"""Synchronized camera and metric bird's-eye visualization for GroundProjection."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from minesafe.geometry.ground_projection import GroundProjectionConfig, GroundProjectionFrame, ground_to_image
from minesafe.domain.models import ZoneStatus


class GroundProjectionViewer:
    HEADER_HEIGHT = 45
    BODY_HEIGHT = 360
    FOOTER_HEIGHT = 48
    TIMELINE_HEIGHT = 104

    def __init__(self, config: GroundProjectionConfig) -> None:
        self.config = config

    def render(self, current: GroundProjectionFrame, history: Sequence[GroundProjectionFrame]) -> np.ndarray:
        width = self.config.width * 2
        canvas = np.full((self.HEADER_HEIGHT + self.BODY_HEIGHT + self.FOOTER_HEIGHT + self.TIMELINE_HEIGHT, width, 3), (19, 26, 29), dtype=np.uint8)
        camera_panel = self._camera_panel(current)
        ground_panel = self._ground_panel(current)
        cv2.putText(canvas, f"CAMERA IMAGE | FRAME {current.frame_index:02d} | t={current.video_time_s:.3f}s", (9, 18), cv2.FONT_HERSHEY_DUPLEX, 0.48, (230, 237, 228), 1, cv2.LINE_AA)
        right_title = f"GROUND PLANE (m) | FRAME {current.frame_index:02d} | t={current.video_time_s:.3f}s"
        cv2.putText(canvas, right_title, (self.config.width + 9, 18), cv2.FONT_HERSHEY_DUPLEX, 0.48, (230, 237, 228), 1, cv2.LINE_AA)
        cv2.putText(canvas, "IDEAL IMAGE PIXELS -> X LATERAL, Y DOWN-RANGE", (9, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (158, 203, 195), 1, cv2.LINE_AA)
        cv2.putText(canvas, "TRUE: GREEN | HOMOGRAPHY: BLUE | FIXED SCALE: AMBER", (self.config.width + 9, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (158, 203, 195), 1, cv2.LINE_AA)
        y = self.HEADER_HEIGHT
        canvas[y : y + self.BODY_HEIGHT, : self.config.width] = camera_panel
        canvas[y : y + self.BODY_HEIGHT, self.config.width :] = ground_panel
        self._draw_status_footer(canvas, current)
        self._draw_timeline(canvas, history)
        return canvas

    def _camera_panel(self, result: GroundProjectionFrame) -> np.ndarray:
        image = np.asarray(result.camera_bgr).copy()
        for x in range(0, self.config.width, 40):
            cv2.line(image, (x, 0), (x, self.config.height - 1), (98, 113, 115), 1, cv2.LINE_AA)
        for y in range(0, self.config.height, 40):
            cv2.line(image, (0, y), (self.config.width - 1, y), (98, 113, 115), 1, cv2.LINE_AA)
        for x in range(0, self.config.width + 1, 100):
            cv2.putText(image, str(x), (min(x + 3, self.config.width - 30), self.config.height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (229, 232, 222), 1, cv2.LINE_AA)

        ground_zone = (
            (self.config.x_min_m, self.config.y_min_m),
            (self.config.x_max_m, self.config.y_min_m),
            (self.config.x_max_m, self.config.y_max_m),
            (self.config.x_min_m, self.config.y_max_m),
        )
        image_zone = np.asarray([[int(round(u)), int(round(v))] for u, v in (ground_to_image(self.config, p) for p in ground_zone)], dtype=np.int32).reshape((-1, 1, 2))
        tint = image.copy()
        cv2.fillPoly(tint, [image_zone], (10, 74, 174), lineType=cv2.LINE_AA)
        cv2.addWeighted(tint, 0.20, image, 0.80, 0, dst=image)
        cv2.polylines(image, [image_zone], True, (43, 154, 249), 2, cv2.LINE_AA)
        cv2.putText(image, "EXCLUSION ZONE", (int(image_zone[0, 0, 0]) + 3, int(image_zone[0, 0, 1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (142, 201, 255), 1, cv2.LINE_AA)
        cv2.rectangle(image, (6, 6), (101, 25), (31, 94, 144), -1)
        cv2.putText(image, "SIMULATION", (10, 20), cv2.FONT_HERSHEY_DUPLEX, 0.36, (255, 235, 194), 1, cv2.LINE_AA)
        if result.detection_present:
            u, v = (int(round(value)) for value in result.image_point_px)
            cv2.rectangle(image, (u - 8, v - 42), (u + 8, v), (68, 220, 185), 2, cv2.LINE_AA)
            cv2.circle(image, (u, v), 6, (38, 238, 246), -1, cv2.LINE_AA)
            cv2.putText(image, f"ID 1 FOOT ({result.image_point_px[0]:.1f},{result.image_point_px[1]:.1f}) px", (min(self.config.width - 200, u + 12), max(42, v - 45)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (248, 248, 230), 1, cv2.LINE_AA)
        else:
            cv2.putText(image, "DETECTION MISSING", (15, 52), cv2.FONT_HERSHEY_DUPLEX, 0.50, (50, 202, 255), 1, cv2.LINE_AA)
        return image

    def _ground_panel(self, result: GroundProjectionFrame) -> np.ndarray:
        image = np.full((self.config.height, self.config.width, 3), (42, 51, 50), dtype=np.uint8)
        for x in range(-2, 3):
            p0, p1 = self._world_to_pixel((float(x), 0.0)), self._world_to_pixel((float(x), 10.0))
            cv2.line(image, p0, p1, (86, 103, 101), 1, cv2.LINE_AA)
            cv2.putText(image, f"{x}m", (p0[0] - 10, self.config.height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (224, 231, 222), 1, cv2.LINE_AA)
        for y in range(0, 11, 1):
            p0, p1 = self._world_to_pixel((-2.0, float(y))), self._world_to_pixel((2.0, float(y)))
            cv2.line(image, p0, p1, (86, 103, 101), 1, cv2.LINE_AA)
            if y % 2 == 0:
                cv2.putText(image, f"{y}m", (5, p0[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (224, 231, 222), 1, cv2.LINE_AA)

        zone = (
            (self.config.x_min_m, self.config.y_min_m),
            (self.config.x_max_m, self.config.y_min_m),
            (self.config.x_max_m, self.config.y_max_m),
            (self.config.x_min_m, self.config.y_max_m),
        )
        contour = np.asarray([self._world_to_pixel(point) for point in zone], dtype=np.int32).reshape((-1, 1, 2))
        tint = image.copy()
        cv2.fillPoly(tint, [contour], (10, 75, 180), lineType=cv2.LINE_AA)
        cv2.addWeighted(tint, 0.24, image, 0.76, 0, dst=image)
        cv2.polylines(image, [contour], True, (44, 156, 251), 2, cv2.LINE_AA)
        cv2.putText(image, "EXCLUSION ZONE", (contour[0, 0, 0] + 5, contour[0, 0, 1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (149, 205, 255), 1, cv2.LINE_AA)

        # The synthetic reference remains visible in a dropout frame for evaluation.
        truth = self._world_to_pixel(result.true_ground_m)
        cv2.circle(image, truth, 8, (99, 225, 139), 2, cv2.LINE_AA)
        if result.homography_ground_m is not None:
            self._draw_cross(image, self._world_to_pixel(result.homography_ground_m), (248, 191, 71))
        if result.fixed_scale_ground_m is not None:
            baseline = self._world_to_pixel(result.fixed_scale_ground_m)
            cv2.drawMarker(image, baseline, (55, 171, 255), cv2.MARKER_DIAMOND, 13, 2, cv2.LINE_AA)
        cv2.putText(image, f"TRUE ({result.true_ground_m[0]:.2f},{result.true_ground_m[1]:.2f})m", (min(self.config.width - 210, truth[0] + 10), max(20, truth[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (128, 242, 164), 1, cv2.LINE_AA)
        cv2.putText(image, "SIMULATION", (10, 20), cv2.FONT_HERSHEY_DUPLEX, 0.36, (255, 235, 194), 1, cv2.LINE_AA)
        return image

    def _world_to_pixel(self, point_m: tuple[float, float]) -> tuple[int, int]:
        x_min, x_max = -2.2, 2.2
        y_min, y_max = 0.0, 10.0
        left, right, top, bottom = 52, self.config.width - 24, 28, self.config.height - 28
        x = left + (point_m[0] - x_min) / (x_max - x_min) * (right - left)
        y = bottom - (point_m[1] - y_min) / (y_max - y_min) * (bottom - top)
        return int(round(x)), int(round(y))

    @staticmethod
    def _draw_cross(image: np.ndarray, center: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = center
        cv2.line(image, (x - 7, y), (x + 7, y), color, 2, cv2.LINE_AA)
        cv2.line(image, (x, y - 7), (x, y + 7), color, 2, cv2.LINE_AA)

    def _draw_status_footer(self, canvas: np.ndarray, result: GroundProjectionFrame) -> None:
        y = self.HEADER_HEIGHT + self.BODY_HEIGHT
        states = (
            ("REF", result.reference_status, (99, 225, 139)),
            ("H", result.homography_status, (248, 191, 71)),
            ("FIXED", result.fixed_scale_status, (55, 171, 255)),
        )
        text = "   |   ".join(f"{label}: {status.value}" for label, status, _ in states)
        cv2.putText(canvas, text, (10, y + 20), cv2.FONT_HERSHEY_DUPLEX, 0.44, (230, 237, 228), 1, cv2.LINE_AA)
        if result.detection_present:
            errors = f"ERROR  H={result.homography_error_m:.4f}m   FIXED={result.fixed_scale_error_m:.3f}m"
        else:
            errors = "NO ESTIMATE: omitted from positional RMSE"
        cv2.putText(canvas, errors, (self.config.width + 10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (183, 212, 203), 1, cv2.LINE_AA)

    def _draw_timeline(self, canvas: np.ndarray, history: Sequence[GroundProjectionFrame]) -> None:
        y0 = self.HEADER_HEIGHT + self.BODY_HEIGHT + self.FOOTER_HEIGHT
        area = canvas[y0 : y0 + self.TIMELINE_HEIGHT]
        cv2.putText(area, "STATE BY FRAME  |  20 FPS  |  one cell = 0.05 s", (10, 18), cv2.FONT_HERSHEY_DUPLEX, 0.44, (227, 234, 225), 1, cv2.LINE_AA)
        rows = (
            ("REFERENCE", "reference_status"),
            ("HOMOGRAPHY", "homography_status"),
            ("FIXED SCALE", "fixed_scale_status"),
        )
        colors = {ZoneStatus.INSIDE: (79, 180, 112), ZoneStatus.OUTSIDE: (58, 83, 204), ZoneStatus.UNKNOWN: (28, 176, 224)}
        x0, cell, gap = 154, 30, 5
        for row_index, (label, attribute) in enumerate(rows):
            y = 28 + row_index * 22
            cv2.putText(area, label, (10, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (205, 219, 210), 1, cv2.LINE_AA)
            for frame in history:
                x = x0 + frame.frame_index * (cell + gap)
                status = getattr(frame, attribute)
                cv2.rectangle(area, (x, y), (x + cell - 2, y + 14), colors[status], -1)
                if frame.frame_index % 5 == 0:
                    cv2.putText(area, str(frame.frame_index), (x + 7, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.27, (247, 247, 236), 1, cv2.LINE_AA)


