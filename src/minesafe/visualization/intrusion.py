"""OpenCV rendering for the pixel-space intrusion workflow pixel-space intrusion baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np


STATE_COLORS = {
    "OUTSIDE": (112, 130, 142),
    "INSIDE": (70, 170, 95),
    "UNKNOWN": (34, 164, 218),
}


def _event_frame_map(events: Sequence[dict[str, Any]]) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    for event in events:
        result.setdefault(int(event["frame_id"]), []).append(str(event["kind"]))
    return result


def render_d03_frame(
    image_bgr: np.ndarray,
    record: dict[str, Any],
    sequence_records: Sequence[dict[str, Any]],
    polygon_px: Sequence[tuple[float, float]],
    events_a: Sequence[dict[str, Any]],
    events_b: Sequence[dict[str, Any]],
    reference_events: Sequence[dict[str, Any]],
    include_boundary: bool,
) -> np.ndarray:
    """Compose camera evidence, the current rule result, and synchronized timelines."""
    height, width = image_bgr.shape[:2]
    panel_width = 310
    header_height = 34
    timeline_height = 126
    canvas = np.full((header_height + height + timeline_height, width + panel_width, 3), (20, 27, 29), dtype=np.uint8)

    cv2.putText(canvas, "CAMERA FRAME | ORIGINAL PIXEL COORDINATES", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (232, 237, 227), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{record['sequence_id']} | {record['partition']} | SIMULATION",
        (width + 12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (194, 220, 207),
        1,
        cv2.LINE_AA,
    )

    camera = image_bgr.copy()
    for x in range(0, width, 40):
        cv2.line(camera, (x, 0), (x, height - 1), (75, 91, 91), 1, cv2.LINE_AA)
    for y in range(0, height, 40):
        cv2.line(camera, (0, y), (width - 1, y), (75, 91, 91), 1, cv2.LINE_AA)
    contour = np.asarray(polygon_px, dtype=np.float32).reshape((-1, 1, 2))
    tint = camera.copy()
    cv2.fillPoly(tint, [contour.astype(np.int32)], (10, 65, 170), lineType=cv2.LINE_AA)
    cv2.addWeighted(tint, 0.16, camera, 0.84, 0, dst=camera)
    cv2.polylines(camera, [contour.astype(np.int32)], True, (44, 150, 255), 2, cv2.LINE_AA)
    cv2.putText(camera, "EXCLUSION ZONE | px", (int(polygon_px[0][0]) + 4, int(polygon_px[0][1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (147, 203, 255), 1, cv2.LINE_AA)

    point_x, point_y = record.get("support_x_px"), record.get("support_y_px")
    if point_x is not None and point_y is not None:
        cv2.circle(camera, (round(float(point_x)), round(float(point_y))), 7, (15, 236, 248), -1, cv2.LINE_AA)
        cv2.circle(camera, (round(float(point_x)), round(float(point_y))), 11, (18, 24, 27), 1, cv2.LINE_AA)
    canvas[header_height : header_height + height, :width] = camera

    info = canvas[header_height : header_height + height, width:]
    info[:] = (25, 33, 35)
    frame_id = int(record["frame_id"])
    timestamp = float(record["video_time_s"])
    entries = [
        (f"FRAME {frame_id:02d} / {len(sequence_records) - 1:02d}", (236, 239, 228)),
        (f"VIDEO TIME  {timestamp:.2f} s", (193, 215, 208)),
        (f"VISIBILITY  {record['visibility']}", (193, 215, 208)),
        ("SUPPORT POINT", (179, 191, 185)),
        (f"({float(point_x):.1f}, {float(point_y):.1f}) px" if point_x is not None else "UNKNOWN / no box", (231, 231, 207)),
        (f"RULE B  {record['state_b']}", STATE_COLORS[str(record["state_b"])]),
        (f"RULE A  {record['state_a']}", STATE_COLORS[str(record["state_a"])]),
        (f"REFERENCE  {record['reference_state']}", STATE_COLORS[str(record["reference_state"])]),
        (f"EDGE  {'INCLUDED' if include_boundary else 'EXCLUDED'}", (179, 191, 185)),
    ]
    for index, (label, color) in enumerate(entries):
        y = 30 + index * 35
        cv2.putText(info, label, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(info, "B: toggle edge rule", (12, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (165, 183, 179), 1, cv2.LINE_AA)

    timeline_y = header_height + height
    timeline = canvas[timeline_y:, :]
    timeline[:] = (17, 24, 27)
    cv2.putText(timeline, "SYNCHRONIZED STATES | yellow cursor = current frame", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (218, 229, 222), 1, cv2.LINE_AA)
    bars = (
        ("A  UNKNOWN -> OUTSIDE FOR EVENT COUNT", "state_a", events_a),
        ("B  UNKNOWN PRESERVED", "state_b", events_b),
        ("SIMULATOR REFERENCE", "reference_state", reference_events),
    )
    label_left, left, right = 10, 285, width + panel_width - 10
    bar_width = right - left
    cell_width = bar_width / max(1, len(sequence_records))
    for row_index, (label, state_key, event_list) in enumerate(bars):
        top = 27 + row_index * 29
        cv2.putText(timeline, label, (label_left, top + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (178, 193, 187), 1, cv2.LINE_AA)
        bar_top = top + 13
        for record_index, item in enumerate(sequence_records):
            x1 = left + round(record_index * cell_width)
            x2 = left + round((record_index + 1) * cell_width)
            state = str(item[state_key])
            cv2.rectangle(timeline, (x1, bar_top), (max(x1, x2 - 1), bar_top + 8), STATE_COLORS[state], -1)
        event_map = _event_frame_map(event_list)
        for event_frame, kinds in event_map.items():
            if 0 <= event_frame < len(sequence_records):
                marker_x = left + round((event_frame + 0.5) * cell_width)
                marker_color = (95, 235, 139) if "ENTRY" in kinds else (95, 145, 250)
                cv2.line(timeline, (marker_x, bar_top - 3), (marker_x, bar_top + 11), marker_color, 2, cv2.LINE_AA)
        if row_index == 1:
            # The raw visibility gaps stay visible as continuous amber sections.
            for record_index, item in enumerate(sequence_records):
                if item["state_b"] == "UNKNOWN":
                    x1 = left + round(record_index * cell_width)
                    x2 = left + round((record_index + 1) * cell_width)
                    cv2.line(timeline, (x1 + 2, bar_top + 4), (max(x1 + 2, x2 - 2), bar_top + 4), (35, 207, 244), 1, cv2.LINE_AA)

    cursor_x = left + round((frame_id + 0.5) * cell_width)
    cv2.line(timeline, (cursor_x, 26), (cursor_x, 117), (28, 233, 251), 2, cv2.LINE_AA)
    cv2.putText(timeline, "Entry marker", (width - 192, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (95, 235, 139), 1, cv2.LINE_AA)
    cv2.putText(timeline, "Exit marker", (width - 88, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (95, 145, 250), 1, cv2.LINE_AA)
    return canvas

