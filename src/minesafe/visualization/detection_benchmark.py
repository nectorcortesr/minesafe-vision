"""Three-panel annotation, HSV mask, and filtered-detection replay for Detection."""

from __future__ import annotations

import cv2
import numpy as np

from minesafe.perception.detection_benchmark import ClipEvaluation, FrameEvaluation
from minesafe.perception.synthetic_detections import Box


class DetectionBenchmarkViewer:
    PANEL_WIDTH = 480
    IMAGE_HEIGHT = 270
    HEADER_HEIGHT = 72
    FOOTER_HEIGHT = 150
    CANVAS_HEIGHT = HEADER_HEIGHT + IMAGE_HEIGHT + FOOTER_HEIGHT
    CANVAS_WIDTH = PANEL_WIDTH * 3

    COLOR_MATCHED = (255, 116, 39)
    COLOR_FALSE_POSITIVE = (0, 153, 255)
    COLOR_REFERENCE = (82, 230, 123)
    COLOR_TEXT = (229, 235, 229)
    COLOR_MUTED = (162, 184, 177)

    def __init__(self, iou_threshold: float) -> None:
        self.iou_threshold = iou_threshold

    def render(
        self,
        current: FrameEvaluation,
        clip: ClipEvaluation,
        active_rule: str = "shape",
    ) -> np.ndarray:
        canvas = self._blank(current, clip)
        self._draw_source_panel(
            canvas,
            0,
            "ANNOTATION + COLOR ONLY",
            current,
            current.color_boxes,
            current.color_metrics,
            active_rule == "color",
        )
        self._draw_mask_panel(canvas, current)
        self._draw_source_panel(
            canvas,
            2,
            f"ANNOTATION + H/W >= {current.shape_threshold:.2f}",
            current,
            current.shape_boxes,
            current.shape_metrics,
            active_rule == "shape",
        )
        self._draw_footer(canvas, current, clip, active_rule)
        return canvas

    def render_comparison(
        self,
        current: FrameEvaluation,
        clip: ClipEvaluation,
        selected_rule: str = "shape",
    ) -> np.ndarray:
        return self.render(current, clip, selected_rule)

    def _blank(self, current: FrameEvaluation, clip: ClipEvaluation) -> np.ndarray:
        canvas = np.full(
            (self.CANVAS_HEIGHT, self.CANVAS_WIDTH, 3),
            (19, 26, 29),
            dtype=np.uint8,
        )
        title = (
            f"Detection  {clip.name.upper()} CLIP  |  FRAME {current.source.annotation.frame_index:02d}  "
            f"|  t={current.source.annotation.timestamp_s:.3f}s  |  SIMULATION"
        )
        cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_DUPLEX, 0.58, self.COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.line(canvas, (0, self.HEADER_HEIGHT - 2), (self.CANVAS_WIDTH, self.HEADER_HEIGHT - 2), (61, 82, 83), 1)
        return canvas

    def _draw_source_panel(
        self,
        canvas: np.ndarray,
        panel_index: int,
        title: str,
        result: FrameEvaluation,
        predictions: tuple[Box, ...],
        metrics,
        active: bool,
    ) -> None:
        x0 = panel_index * self.PANEL_WIDTH
        cv2.putText(canvas, title, (x0 + 10, self.HEADER_HEIGHT - 11), cv2.FONT_HERSHEY_DUPLEX, 0.36, self.COLOR_TEXT, 1, cv2.LINE_AA)
        image = cv2.resize(
            result.source.image_bgr,
            (self.PANEL_WIDTH, self.IMAGE_HEIGHT),
            interpolation=cv2.INTER_NEAREST,
        )
        self._draw_annotation_and_predictions(image, result, predictions, metrics)
        y0 = self.HEADER_HEIGHT
        canvas[y0 : y0 + self.IMAGE_HEIGHT, x0 : x0 + self.PANEL_WIDTH] = image
        self._draw_frame_metrics(canvas, x0, y0 + self.IMAGE_HEIGHT, metrics, len(predictions))
        if active:
            cv2.rectangle(
                canvas,
                (x0 + 2, self.HEADER_HEIGHT - 4),
                (x0 + self.PANEL_WIDTH - 3, self.CANVAS_HEIGHT - 3),
                (69, 187, 241),
                2,
            )

    def _draw_annotation_and_predictions(
        self,
        image: np.ndarray,
        result: FrameEvaluation,
        predictions: tuple[Box, ...],
        metrics,
    ) -> None:
        x_scale = self.PANEL_WIDTH / result.source.image_bgr.shape[1]
        y_scale = self.IMAGE_HEIGHT / result.source.image_bgr.shape[0]

        def scaled(box: Box) -> tuple[int, int, int, int]:
            x1, y1, x2, y2 = box
            return (
                int(round(x1 * x_scale)),
                int(round(y1 * y_scale)),
                int(round(x2 * x_scale)),
                int(round(y2 * y_scale)),
            )

        annotation = result.source.annotation
        if annotation.pedestrian_box_xyxy is not None:
            x1, y1, x2, y2 = scaled(annotation.pedestrian_box_xyxy)
            cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), self.COLOR_REFERENCE, 3, cv2.LINE_AA)
            footpoint = annotation.footpoint_px
            if footpoint is not None:
                foot_x = int(round(footpoint[0] * x_scale))
                foot_y = int(round(footpoint[1] * y_scale))
                cv2.circle(image, (foot_x, foot_y), 4, self.COLOR_REFERENCE, -1, cv2.LINE_AA)
            cv2.putText(image, "GT P1", (x1, max(13, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, self.COLOR_REFERENCE, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(image, (7, 8), (244, 31), (13, 35, 41), -1)
            cv2.putText(image, "GT NOT_VISIBLE | POSITION UNKNOWN", (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.33, (39, 207, 246), 1, cv2.LINE_AA)

        matched_prediction_indices = {pair[0] for pair in metrics.matched_pairs}
        for prediction_index, box in enumerate(predictions):
            x1, y1, x2, y2 = scaled(box)
            color = self.COLOR_MATCHED if prediction_index in matched_prediction_indices else self.COLOR_FALSE_POSITIVE
            cv2.rectangle(image, (x1 + 2, y1 + 2), (x2 - 3, y2 - 3), color, 1, cv2.LINE_AA)
            label = "DET" if prediction_index in matched_prediction_indices else "FP"
            cv2.putText(image, label, (x1 + 2, min(self.IMAGE_HEIGHT - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1, cv2.LINE_AA)

        if annotation.footpoint_px is not None:
            px, py = annotation.footpoint_px
            cv2.putText(
                image,
                f"FOOT ({px:.0f},{py:.0f}) px",
                (6, self.IMAGE_HEIGHT - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                self.COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )

    def _draw_mask_panel(self, canvas: np.ndarray, result: FrameEvaluation) -> None:
        x0 = self.PANEL_WIDTH
        cv2.putText(canvas, f"HSV MASK | RAW COMPONENTS {len(result.color_boxes)}", (x0 + 10, self.HEADER_HEIGHT - 11), cv2.FONT_HERSHEY_DUPLEX, 0.36, self.COLOR_TEXT, 1, cv2.LINE_AA)
        mask_bgr = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
        mask_view = cv2.resize(mask_bgr, (self.PANEL_WIDTH, self.IMAGE_HEIGHT), interpolation=cv2.INTER_NEAREST)
        for box in result.color_boxes:
            x1, y1, x2, y2 = box
            sx = self.PANEL_WIDTH / result.source.image_bgr.shape[1]
            sy = self.IMAGE_HEIGHT / result.source.image_bgr.shape[0]
            first = (int(round(x1 * sx)), int(round(y1 * sy)))
            second = (int(round(x2 * sx)), int(round(y2 * sy)))
            cv2.rectangle(mask_view, first, (second[0] - 1, second[1] - 1), self.COLOR_MATCHED, 1, cv2.LINE_AA)
        y0 = self.HEADER_HEIGHT
        canvas[y0 : y0 + self.IMAGE_HEIGHT, x0 : x0 + self.PANEL_WIDTH] = mask_view
        visibility = "VISIBLE" if result.source.annotation.visible else "NOT_VISIBLE / UNKNOWN"
        self._draw_frame_metrics(canvas, x0, y0 + self.IMAGE_HEIGHT, result.color_metrics, len(result.color_boxes))
        cv2.putText(canvas, f"REFERENCE: {visibility}", (x0 + 10, y0 + self.IMAGE_HEIGHT + 79), cv2.FONT_HERSHEY_SIMPLEX, 0.36, self.COLOR_MUTED, 1, cv2.LINE_AA)

    def _draw_frame_metrics(self, canvas: np.ndarray, x0: int, y0: int, metrics, count: int) -> None:
        cv2.putText(canvas, f"proposals {count}   TP {metrics.tp}   FP {metrics.fp}   FN {metrics.fn}", (x0 + 10, y0 + 25), cv2.FONT_HERSHEY_DUPLEX, 0.41, self.COLOR_TEXT, 1, cv2.LINE_AA)
        recall = "n/a" if metrics.recall is None else f"{metrics.recall:.0%}"
        cv2.putText(canvas, f"precision {metrics.precision:.1%}   visible recall {recall}   match IoU >= {self.iou_threshold:.2f}", (x0 + 10, y0 + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.34, self.COLOR_MUTED, 1, cv2.LINE_AA)

    def _draw_footer(
        self,
        canvas: np.ndarray,
        current: FrameEvaluation,
        clip: ClipEvaluation,
        active_rule: str,
    ) -> None:
        footer_y = self.HEADER_HEIGHT + self.IMAGE_HEIGHT + self.FOOTER_HEIGHT - 12
        active_label = "COLOR ONLY" if active_rule == "color" else f"COLOR + SHAPE (h/w >= {current.shape_threshold:.2f})"
        cv2.putText(canvas, f"ACTIVE OVERLAY: {active_label}   |   F toggles on this frame", (12, footer_y), cv2.FONT_HERSHEY_DUPLEX, 0.44, (116, 202, 255), 1, cv2.LINE_AA)
        visibility = "VISIBLE" if current.source.annotation.visible else "NOT_VISIBLE; support position UNKNOWN"
        cv2.putText(canvas, f"{clip.name.upper()} totals: color TP/FP/FN {clip.color_total.tp}/{clip.color_total.fp}/{clip.color_total.fn}   |   shape {clip.shape_total.tp}/{clip.shape_total.fp}/{clip.shape_total.fn}   |   {clip.unobserved_frames} hidden frames", (12, footer_y - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.37, self.COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"FRAME STATUS: {visibility}   |   Space pause/resume   N step   R restart   Q quit", (12, footer_y - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.37, self.COLOR_MUTED, 1, cv2.LINE_AA)
