"""Synchronized two-method tracking viewer for Tracking."""

from __future__ import annotations

import cv2
import numpy as np

from minesafe.evaluation.tracking_metrics import TrackingInputFrame, TrackingScenarioMetrics
from minesafe.perception.tracker import PredictedTrack, TrackingFrame, TrackObservation


class TrackingViewer:
    HEADER_HEIGHT = 56
    BODY_HEIGHT = 360
    SUMMARY_HEIGHT = 50
    TIMELINE_HEIGHT = 94
    CANVAS_HEIGHT = HEADER_HEIGHT + BODY_HEIGHT + SUMMARY_HEIGHT + TIMELINE_HEIGHT
    CANVAS_WIDTH = 1280
    PALETTE = (
        (0, 190, 255),
        (255, 105, 190),
        (110, 235, 100),
        (236, 220, 60),
        (205, 110, 255),
        (70, 235, 230),
    )

    def render(
        self,
        frame_index: int,
        scenario: str,
        inputs: list[TrackingInputFrame],
        last_position: TrackingScenarioMetrics,
        constant_velocity: TrackingScenarioMetrics,
    ) -> np.ndarray:
        current = inputs[frame_index]
        last_result = last_position.tracking_frames[frame_index]
        velocity_result = constant_velocity.tracking_frames[frame_index]
        canvas = np.full((self.CANVAS_HEIGHT, self.CANVAS_WIDTH, 3), (18, 25, 28), dtype=np.uint8)
        cv2.putText(
            canvas,
            f"Tracking TEMPORAL ASSOCIATION  |  {scenario.upper()}  |  FRAME {frame_index:02d}/19  |  t={current.source.timestamp_s:.3f}s  |  SIMULATION",
            (12, 25),
            cv2.FONT_HERSHEY_DUPLEX,
            0.53,
            (229, 235, 228),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(canvas, "LAST OBSERVED POSITION", (12, 49), cv2.FONT_HERSHEY_DUPLEX, 0.40, (173, 205, 198), 1, cv2.LINE_AA)
        cv2.putText(canvas, "CONSTANT-VELOCITY EXTRAPOLATION", (652, 49), cv2.FONT_HERSHEY_DUPLEX, 0.40, (173, 205, 198), 1, cv2.LINE_AA)
        left = self._draw_tracking_panel(current, last_result)
        right = self._draw_tracking_panel(current, velocity_result)
        body_y = self.HEADER_HEIGHT
        canvas[body_y : body_y + self.BODY_HEIGHT, :640] = left
        canvas[body_y : body_y + self.BODY_HEIGHT, 640:] = right
        self._draw_summary(canvas, last_position, constant_velocity)
        self._draw_timeline(canvas, frame_index, inputs, last_position, constant_velocity)
        return canvas

    def render_turnaround_evidence(
        self,
        inputs: list[TrackingInputFrame],
        last_position: TrackingScenarioMetrics,
        constant_velocity: TrackingScenarioMetrics,
        first_frame: int = 8,
        last_frame: int = 12,
    ) -> np.ndarray:
        rows = [
            self.render(index, "turnaround", inputs, last_position, constant_velocity)
            for index in range(first_frame, last_frame + 1)
        ]
        return cv2.vconcat(rows)

    def _draw_tracking_panel(self, current: TrackingInputFrame, result: TrackingFrame) -> np.ndarray:
        image = current.source.image_bgr.copy()
        for x in range(0, image.shape[1], 80):
            cv2.line(image, (x, 0), (x, image.shape[0] - 1), (89, 101, 101), 1, cv2.LINE_AA)
        for y in range(0, image.shape[0], 60):
            cv2.line(image, (0, y), (image.shape[1] - 1, y), (89, 101, 101), 1, cv2.LINE_AA)

        for prediction in result.predictions:
            color = self._track_color(prediction.track_id)
            self._draw_dashed_box(image, prediction.bbox_xyxy, color)
            point = tuple(int(round(value)) for value in prediction.footpoint_px)
            self._draw_dashed_cross(image, point, color)
            x1, y1, _, _ = prediction.bbox_xyxy
            cv2.putText(
                image,
                f"ID {prediction.track_id} PRED",
                (max(5, x1), max(20, y1 - 7 - (prediction.track_id % 2) * 13)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                color,
                1,
                cv2.LINE_AA,
            )

        for observation in result.observations:
            color = self._track_color(observation.track_id)
            self._draw_solid_box(image, observation.bbox_xyxy, color)
            point = tuple(int(round(value)) for value in observation.footpoint_px)
            cv2.circle(image, point, 5, color, -1, cv2.LINE_AA)
            x1, y1, _, _ = observation.bbox_xyxy
            cv2.putText(
                image,
                f"ID {observation.track_id}",
                (max(5, x1), max(20, y1 - 7 - (observation.track_id % 2) * 13)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                color,
                1,
                cv2.LINE_AA,
            )

        if not result.observations:
            cv2.rectangle(image, (8, 38), (211, 62), (25, 44, 48), -1)
            cv2.putText(image, "NO OBSERVATION", (14, 55), cv2.FONT_HERSHEY_DUPLEX, 0.45, (80, 209, 245), 1, cv2.LINE_AA)
        for index, track_id in enumerate(result.expired_track_ids):
            cv2.putText(image, f"ID {track_id} EXPIRED", (8, image.shape[0] - 13 - index * 18), cv2.FONT_HERSHEY_DUPLEX, 0.40, (79, 100, 255), 1, cv2.LINE_AA)
        return image

    def _draw_summary(
        self,
        canvas: np.ndarray,
        last_position: TrackingScenarioMetrics,
        constant_velocity: TrackingScenarioMetrics,
    ) -> None:
        y = self.HEADER_HEIGHT + self.BODY_HEIGHT
        for column, result in enumerate((last_position, constant_velocity)):
            x = column * 640 + 12
            text = (
                f"OBSERVED {result.associated_visible_observations}/"
                f"{result.visible_reference_observations} ({result.coverage:.0%})  |  "
                f"ID SWITCHES {result.id_switches}  |  GAPS {result.unobserved_frames}"
            )
            cv2.putText(canvas, text, (x, y + 22), cv2.FONT_HERSHEY_DUPLEX, 0.40, (228, 235, 228), 1, cv2.LINE_AA)
            exp = ",".join(f"{track}@{frame}" for frame, track in result.expiration_events) or "none"
            cv2.putText(canvas, f"EXPIRED TRACKS (frame:ID): {exp}", (x, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (168, 194, 185), 1, cv2.LINE_AA)

    def _draw_timeline(
        self,
        canvas: np.ndarray,
        current_index: int,
        inputs: list[TrackingInputFrame],
        last_position: TrackingScenarioMetrics,
        constant_velocity: TrackingScenarioMetrics,
    ) -> None:
        y0 = self.HEADER_HEIGHT + self.BODY_HEIGHT + self.SUMMARY_HEIGHT
        area = canvas[y0 : y0 + self.TIMELINE_HEIGHT]
        cv2.putText(area, "OBSERVATION TIMELINE  |  GREEN: OBSERVED  |  AMBER: NOT_OBSERVED", (12, 17), cv2.FONT_HERSHEY_DUPLEX, 0.39, (220, 231, 224), 1, cv2.LINE_AA)
        rows = (("LAST POSITION", last_position), ("VELOCITY", constant_velocity))
        x0, cell_width, cell_step = 139, 49, 56
        for row_index, (label, result) in enumerate(rows):
            y = 28 + row_index * 27
            cv2.putText(area, label, (12, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 209, 199), 1, cv2.LINE_AA)
            for index, tracking_frame in enumerate(result.tracking_frames):
                x = x0 + index * cell_step
                observed = bool(tracking_frame.observations)
                color = (63, 147, 94) if observed else (28, 157, 204)
                cv2.rectangle(area, (x, y), (x + cell_width, y + 18), color, -1)
                if index % 4 == 0 or index == current_index:
                    cv2.putText(area, str(index), (x + 17, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (247, 247, 237), 1, cv2.LINE_AA)
                if index == current_index:
                    cv2.rectangle(area, (x - 1, y - 1), (x + cell_width + 1, y + 19), (238, 242, 236), 1)

    @classmethod
    def _track_color(cls, track_id: int) -> tuple[int, int, int]:
        return cls.PALETTE[(track_id - 1) % len(cls.PALETTE)]

    @staticmethod
    def _draw_solid_box(image: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_dashed_box(image: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = box
        step = 9
        for x in range(x1, x2, step * 2):
            cv2.line(image, (x, y1), (min(x + step, x2 - 1), y1), color, 2, cv2.LINE_AA)
            cv2.line(image, (x, y2 - 1), (min(x + step, x2 - 1), y2 - 1), color, 2, cv2.LINE_AA)
        for y in range(y1, y2, step * 2):
            cv2.line(image, (x1, y), (x1, min(y + step, y2 - 1)), color, 2, cv2.LINE_AA)
            cv2.line(image, (x2 - 1, y), (x2 - 1, min(y + step, y2 - 1)), color, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_dashed_cross(image: np.ndarray, point: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = point
        cv2.line(image, (x - 8, y), (x - 3, y), color, 2, cv2.LINE_AA)
        cv2.line(image, (x + 3, y), (x + 8, y), color, 2, cv2.LINE_AA)
        cv2.line(image, (x, y - 8), (x, y - 3), color, 2, cv2.LINE_AA)
        cv2.line(image, (x, y + 3), (x, y + 8), color, 2, cv2.LINE_AA)
