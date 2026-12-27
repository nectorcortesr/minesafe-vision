"""OpenCV annotation and interactive replay controls."""

from __future__ import annotations

from time import perf_counter_ns
from collections.abc import Sequence

import cv2
import numpy as np

from minesafe.domain.models import Detection, ZoneStatus


class MineSafetyVisualizer:
    def __init__(self, width: int = 640, height: int = 360, zone_name: str = "Exclusion zone") -> None:
        self.width = width
        self.height = height
        self.zone_name = zone_name

    def render(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        total_frames: int,
        video_time_s: float,
        vertices_px: Sequence[tuple[float, float]],
        detection: Detection | None,
        status: ZoneStatus,
        rule_latency_ms: float,
    ) -> tuple[np.ndarray, float]:
        """Draw the evidence overlay and return measured overlay-stage time.

        The timing panel is drawn during the measured pass. Its numeric values
        are refreshed once after the timer stops, so the displayed measurement
        does not recursively include its own final refresh.
        """
        started_ns = perf_counter_ns()
        canvas = frame_bgr.copy()
        self._draw_grid(canvas)
        self._draw_zone(canvas, vertices_px)
        self._draw_detection(canvas, detection)
        self._draw_status(canvas, frame_index, total_frames, video_time_s, status, detection)
        self._draw_metrics(canvas, rule_latency_ms, 0.0, 0.0)
        overlay_latency_ms = (perf_counter_ns() - started_ns) / 1_000_000.0

        measured_stage_ms = rule_latency_ms + overlay_latency_ms
        stage_fps = 1000.0 / measured_stage_ms if measured_stage_ms > 0 else 0.0
        self._draw_metrics(canvas, rule_latency_ms, overlay_latency_ms, stage_fps)
        return canvas, overlay_latency_ms

    def _draw_grid(self, canvas: np.ndarray) -> None:
        color = (108, 119, 119)
        for x in range(0, self.width, 40):
            cv2.line(canvas, (x, 0), (x, self.height - 1), color, 1, cv2.LINE_AA)
        for y in range(0, self.height, 40):
            cv2.line(canvas, (0, y), (self.width - 1, y), color, 1, cv2.LINE_AA)
        for x in range(0, self.width + 1, 100):
            cv2.putText(canvas, str(x), (min(x + 3, self.width - 34), self.height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (224, 230, 222), 1, cv2.LINE_AA)
        for y in range(0, self.height + 1, 100):
            cv2.putText(canvas, str(y), (4, min(y + 12, self.height - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (224, 230, 222), 1, cv2.LINE_AA)

    def _draw_zone(self, canvas: np.ndarray, vertices_px: Sequence[tuple[float, float]]) -> None:
        contour = np.asarray(vertices_px, dtype=np.int32).reshape((-1, 1, 2))
        tint = canvas.copy()
        cv2.fillPoly(tint, [contour], (12, 83, 196), lineType=cv2.LINE_AA)
        cv2.addWeighted(tint, 0.22, canvas, 0.78, 0, dst=canvas)
        cv2.polylines(canvas, [contour], True, (45, 151, 246), 2, cv2.LINE_AA)
        cv2.putText(canvas, self.zone_name.upper(), (int(vertices_px[0][0]) + 5, int(vertices_px[0][1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (117, 190, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_detection(canvas: np.ndarray, detection: Detection | None) -> None:
        if detection is None:
            return
        x1, y1, x2, y2 = detection.bbox_xyxy
        foot_x, foot_y = detection.footpoint_px
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (68, 220, 185), 2, cv2.LINE_AA)
        cv2.circle(canvas, (foot_x, foot_y), 5, (30, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (foot_x, foot_y), 8, (19, 31, 33), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"ID {detection.track_id}  {detection.class_name.upper()} {detection.confidence:.2f}", (x1 - 9, max(94, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (196, 255, 237), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"({foot_x}, {foot_y}) px", (foot_x + 8, foot_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 245, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_status(
        canvas: np.ndarray,
        frame_index: int,
        total_frames: int,
        video_time_s: float,
        status: ZoneStatus,
        detection: Detection | None,
    ) -> None:
        cv2.rectangle(canvas, (9, 8), (282, 90), (18, 26, 29), -1)
        cv2.rectangle(canvas, (9, 8), (282, 90), (94, 116, 116), 1)
        cv2.rectangle(canvas, (18, 15), (119, 34), (31, 94, 144), -1)
        cv2.putText(canvas, "SIMULATION", (24, 29), cv2.FONT_HERSHEY_DUPLEX, 0.49, (255, 235, 194), 1, cv2.LINE_AA)
        cv2.putText(canvas, "M I N E S A F E   /   PERCEPTION", (130, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (209, 218, 211), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"FRAME {frame_index:02d}/{total_frames - 1:02d}     VIDEO {video_time_s:04.2f} s", (19, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (238, 242, 233), 1, cv2.LINE_AA)
        identity = f"TRACK {detection.track_id:02d}  PERSON  CONF {detection.confidence:.2f}" if detection else "TRACK --  DETECTION MISSING"
        cv2.putText(canvas, identity, (19, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (168, 221, 212), 1, cv2.LINE_AA)
        status_color = {
            ZoneStatus.INSIDE: (70, 107, 255),
            ZoneStatus.OUTSIDE: (118, 225, 164),
            ZoneStatus.UNKNOWN: (65, 204, 255),
        }[status]
        cv2.putText(canvas, status.value, (19, 84), cv2.FONT_HERSHEY_DUPLEX, 0.49, status_color, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_metrics(canvas: np.ndarray, rule_ms: float, overlay_ms: float, stage_fps: float) -> None:
        x0, y0, x1, y1 = 447, 10, 630, 65
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (18, 26, 29), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (94, 116, 116), 1)
        cv2.putText(canvas, f"RULE       {rule_ms:7.3f} ms", (x0 + 8, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (232, 237, 228), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"OVERLAY    {overlay_ms:7.3f} ms", (x0 + 8, y0 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (232, 237, 228), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"STAGE RATE {stage_fps:7.1f} fps", (x0 + 8, y0 + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 223, 206), 1, cv2.LINE_AA)
