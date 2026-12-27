"""Planar image-pixel to metric-ground homography."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageToGroundHomography:
    """A 3x3 matrix whose direction is image pixels -> ground meters."""

    matrix: np.ndarray

    @classmethod
    def fit(
        cls,
        image_points_px: Sequence[tuple[float, float]],
        ground_points_m: Sequence[tuple[float, float]],
    ) -> "ImageToGroundHomography":
        if len(image_points_px) != len(ground_points_m) or len(image_points_px) < 4:
            raise ValueError("At least four paired image/ground points are required")
        source = np.asarray(image_points_px, dtype=np.float64).reshape((-1, 1, 2))
        destination = np.asarray(ground_points_m, dtype=np.float64).reshape((-1, 1, 2))
        matrix, _ = cv2.findHomography(source, destination, method=0)
        if matrix is None or not np.isfinite(matrix).all():
            raise ValueError("Could not estimate a finite image-to-ground homography")
        return cls(matrix.astype(np.float64))

    def image_to_ground(self, point_px: tuple[float, float]) -> tuple[float, float]:
        """Project one ideal-image point into metric ground coordinates."""
        vector = self.matrix @ np.asarray([point_px[0], point_px[1], 1.0], dtype=np.float64)
        if abs(vector[2]) < 1e-12:
            raise ValueError("Image point maps to infinity under the homography")
        return float(vector[0] / vector[2]), float(vector[1] / vector[2])
