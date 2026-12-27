"""Image-pixel point-in-polygon safety rule."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from minesafe.domain.models import Detection, ZoneStatus


def point_in_polygon_inclusive(point_px: tuple[int | float, int | float], vertices_px: Sequence[tuple[float, float]]) -> bool:
    """Return true for points inside or on the boundary of a pixel polygon."""
    if len(vertices_px) < 3:
        raise ValueError("A polygon needs at least three vertices")
    contour = np.asarray(vertices_px, dtype=np.float32).reshape((-1, 1, 2))
    signed_distance = cv2.pointPolygonTest(contour, (float(point_px[0]), float(point_px[1])), False)
    return signed_distance >= 0


def evaluate_detection(detection: Detection | None, vertices_px: Sequence[tuple[float, float]]) -> ZoneStatus:
    """Classify the support point; absence is explicitly UNKNOWN."""
    if detection is None:
        return ZoneStatus.UNKNOWN
    if point_in_polygon_inclusive(detection.footpoint_px, vertices_px):
        return ZoneStatus.INSIDE
    return ZoneStatus.OUTSIDE
