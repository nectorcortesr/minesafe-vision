"""Minimal OpenCV replay overlay for annotation alignment reference annotations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from minesafe.datasets.annotation_reader import BOX_FIELDS


def render_m1_overlay(
    image_bgr: np.ndarray,
    row: dict[str, Any],
    frame_count: int,
    fps: int,
    polygon_px: Sequence[tuple[float, float]],
    video_frame_id: int | None = None,
) -> np.ndarray:
    """Compose reference geometry and frame identity over a decoded image."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    for x in range(0, width, 40):
        cv2.line(canvas, (x, 0), (x, height - 1), (93, 104, 103), 1, cv2.LINE_AA)
    for y in range(0, height, 40):
        cv2.line(canvas, (0, y), (width - 1, y), (93, 104, 103), 1, cv2.LINE_AA)
    for x in range(0, width + 1, 100):
        cv2.putText(canvas, str(x), (min(x + 3, width - 30), height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (228, 234, 224), 1, cv2.LINE_AA)
    for y in range(0, height + 1, 100):
        cv2.putText(canvas, str(y), (4, min(y + 12, height - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (228, 234, 224), 1, cv2.LINE_AA)

    contour = np.asarray(polygon_px, dtype=np.int32).reshape((-1, 1, 2))
    tinted = canvas.copy()
    cv2.fillPoly(tinted, [contour], (12, 76, 183), lineType=cv2.LINE_AA)
    cv2.addWeighted(tinted, 0.18, canvas, 0.82, 0, dst=canvas)
    cv2.polylines(canvas, [contour], True, (38, 146, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "EXCLUSION ZONE | image px", (int(polygon_px[0][0]) + 4, int(polygon_px[0][1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (138, 200, 255), 1, cv2.LINE_AA)

    annotation_frame_id = int(row["frame_id"])
    frame_id = annotation_frame_id if video_frame_id is None else video_frame_id
    timestamp = frame_id / fps
    visibility = str(row["visibility"])
    box_text = "no box"
    if visibility == "VISIBLE":
        x1, y1, x2, y2 = (int(row[name]) for name in BOX_FIELDS)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (67, 226, 190), 2, cv2.LINE_AA)
        cv2.putText(canvas, "GT pedestrian-01", (x1, max(82, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (187, 255, 228), 1, cv2.LINE_AA)
        cv2.circle(canvas, ((x1 + x2) // 2, y2), 4, (15, 239, 255), -1, cv2.LINE_AA)
        box_text = f"xyxy=({x1},{y1},{x2},{y2}) px"

    cv2.rectangle(canvas, (8, 7), (485, 94), (17, 25, 28), -1)
    cv2.rectangle(canvas, (8, 7), (485, 94), (102, 124, 122), 1)
    cv2.rectangle(canvas, (16, 14), (115, 33), (35, 92, 144), -1)
    cv2.putText(canvas, "SIMULATION", (22, 28), cv2.FONT_HERSHEY_DUPLEX, 0.45, (254, 239, 214), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{row['sequence_id']}  |  video frame {frame_id:02d}/{frame_count - 1:02d}", (124, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (234, 239, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"video t={timestamp:.2f}s  |  {visibility}  |  {box_text}", (18, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (192, 228, 217), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"LABEL KEY: frame {annotation_frame_id:02d}  |  ORIGIN: SIMULATOR REFERENCE", (18, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 194, 190), 1, cv2.LINE_AA)
    return canvas


def render_visibility_diagnostic(
    image_bgr: np.ndarray,
    row: dict[str, Any],
    frame_count: int,
    fps: int,
    polygon_px: Sequence[tuple[float, float]],
    visibility_by_frame: Sequence[str],
    video_frame_id: int,
    view_width: int = 560,
) -> np.ndarray:
    """Show one source frame beside its annotation and visibility timeline."""
    if len(visibility_by_frame) != frame_count:
        raise ValueError("visibility timeline length must equal frame_count")
    if not 0 <= video_frame_id < frame_count:
        raise IndexError("video_frame_id is outside the visibility timeline")
    if int(row["frame_id"]) != video_frame_id:
        raise ValueError("side-by-side panels must use the annotation for the current video frame")

    view_height = max(1, round(image_bgr.shape[0] * view_width / image_bgr.shape[1]))
    original = cv2.resize(image_bgr, (view_width, view_height), interpolation=cv2.INTER_AREA)
    annotated = render_m1_overlay(image_bgr, row, frame_count, fps, polygon_px, video_frame_id)
    annotated = cv2.resize(annotated, (view_width, view_height), interpolation=cv2.INTER_AREA)
    timestamp = video_frame_id / fps
    panel_header_height = 30
    panel_gap = 12
    panel_width = view_width * 2 + panel_gap
    panels = np.full((view_height + panel_header_height, panel_width, 3), (18, 25, 27), dtype=np.uint8)
    cv2.putText(panels, f"ORIGINAL  |  VIDEO FRAME {video_frame_id:02d}  |  {timestamp:.2f}s", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (234, 239, 229), 1, cv2.LINE_AA)
    right_x = view_width + panel_gap
    cv2.putText(panels, f"ANNOTATED  |  VIDEO FRAME {video_frame_id:02d}  |  {timestamp:.2f}s", (right_x + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (234, 239, 229), 1, cv2.LINE_AA)
    panels[panel_header_height:, :view_width] = original
    panels[panel_header_height:, right_x:right_x + view_width] = annotated

    timeline_height = 75
    timeline = np.full((timeline_height, panel_width, 3), (17, 24, 27), dtype=np.uint8)
    current_visibility = visibility_by_frame[video_frame_id]
    cv2.putText(
        timeline,
        f"VISIBILITY  |  FRAME {video_frame_id:02d}/{frame_count - 1:02d}  |  VIDEO {timestamp:.2f}s  |  {current_visibility}",
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (226, 234, 226),
        1,
        cv2.LINE_AA,
    )
    bar_left, bar_right = 8, panel_width - 8
    bar_top, bar_bottom = 29, 51
    bar_width = bar_right - bar_left
    colors = {"VISIBLE": (66, 158, 94), "NOT_OBSERVED": (30, 153, 200)}
    for index, visibility in enumerate(visibility_by_frame):
        x1 = bar_left + round(index * bar_width / frame_count)
        x2 = bar_left + round((index + 1) * bar_width / frame_count)
        color = colors.get(visibility, (100, 100, 100))
        cv2.rectangle(timeline, (x1, bar_top), (max(x1, x2 - 1), bar_bottom), color, -1)

    cursor_x = bar_left + round((video_frame_id + 0.5) * bar_width / frame_count)
    cv2.line(timeline, (cursor_x, bar_top - 5), (cursor_x, bar_bottom + 4), (31, 238, 255), 2, cv2.LINE_AA)
    for tick in range(0, frame_count, 10):
        tick_x = bar_left + round(tick * bar_width / frame_count)
        cv2.putText(timeline, str(tick), (tick_x, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (177, 192, 187), 1, cv2.LINE_AA)
    cv2.putText(timeline, "VISIBLE", (panel_width - 154, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (116, 220, 145), 1, cv2.LINE_AA)
    cv2.putText(timeline, "NOT_OBSERVED", (panel_width - 82, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (131, 210, 240), 1, cv2.LINE_AA)
    return np.vstack((panels, timeline))

