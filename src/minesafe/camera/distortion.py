"""Configurable radial lens distortion and iterative point correction."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


@dataclass(frozen=True)
class PointCorrection:
    point_px: tuple[float, float]
    reprojection_error_px: float
    iterations: int


class RadialDistortionModel:
    """Pinhole camera with one configurable radial coefficient k1."""

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k1: float,
        image_size: tuple[int, int] | None = None,
        max_iterations: int = 50,
    ) -> None:
        if fx <= 0 or fy <= 0:
            raise ValueError("Camera focal lengths must be positive")
        self.fx, self.fy = float(fx), float(fy)
        self.cx, self.cy = float(cx), float(cy)
        self.k1 = float(k1)
        self.max_iterations = int(max_iterations)
        self.width, self.height = image_size if image_size is not None else (0, 0)
        self._distorted_to_ideal_map: tuple[np.ndarray, np.ndarray] | None = None
        self._ideal_to_distorted_map: tuple[np.ndarray, np.ndarray] | None = None
        if image_size is not None:
            if min(image_size) <= 0:
                raise ValueError("Image dimensions must be positive")
            self._build_image_maps()

    def distort_point(self, point_px: tuple[float, float]) -> tuple[float, float]:
        """Map an ideal pixel into the distorted camera image."""
        x, y = point_px
        u = (float(x) - self.cx) / self.fx
        v = (float(y) - self.cy) / self.fy
        radial = 1.0 + self.k1 * (u * u + v * v)
        return self.cx + self.fx * u * radial, self.cy + self.fy * v * radial

    def correct_point(
        self,
        distorted_point_px: tuple[float, float],
        tolerance_px: float = 1e-6,
        max_iterations: int | None = None,
    ) -> PointCorrection:
        """Invert radial distortion by fixed-point iteration.

        Iteration remains in normalized float coordinates. Rounding is left to
        the renderer; the reported reprojection residual is measured in pixels.
        """
        xd = (float(distorted_point_px[0]) - self.cx) / self.fx
        yd = (float(distorted_point_px[1]) - self.cy) / self.fy
        xu, yu = xd, yd
        limit = self.max_iterations if max_iterations is None else int(max_iterations)
        for iteration in range(1, limit + 1):
            radial = 1.0 + self.k1 * (xu * xu + yu * yu)
            if radial <= 0.0:
                raise ValueError("Radial model is non-invertible at this point")
            xu, yu = xd / radial, yd / radial
            corrected = (self.cx + self.fx * xu, self.cy + self.fy * yu)
            reprojection = self.distort_point(corrected)
            residual = hypot(reprojection[0] - distorted_point_px[0], reprojection[1] - distorted_point_px[1])
            if residual <= tolerance_px:
                return PointCorrection(corrected, residual, iteration)
        raise RuntimeError(f"Radial correction did not converge within {limit} iterations")

    def distort_image(self, ideal_bgr: np.ndarray) -> np.ndarray:
        """Render an ideal image through the synthetic radial lens model."""
        if self._distorted_to_ideal_map is None:
            self._build_image_maps()
        assert self._distorted_to_ideal_map is not None
        return cv2.remap(
            ideal_bgr,
            self._distorted_to_ideal_map[0],
            self._distorted_to_ideal_map[1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(12, 17, 20),
        )

    def undistort_image(self, distorted_bgr: np.ndarray) -> np.ndarray:
        """Resample the distorted image back onto the ideal pixel grid."""
        if self._ideal_to_distorted_map is None:
            self._build_image_maps()
        assert self._ideal_to_distorted_map is not None
        return cv2.remap(
            distorted_bgr,
            self._ideal_to_distorted_map[0],
            self._ideal_to_distorted_map[1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(12, 17, 20),
        )

    def _build_image_maps(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image dimensions are required to build remap tables")
        x_px, y_px = np.meshgrid(
            np.arange(self.width, dtype=np.float32),
            np.arange(self.height, dtype=np.float32),
        )

        # For each distorted output pixel, iteratively find its ideal source.
        xd = (x_px - self.cx) / self.fx
        yd = (y_px - self.cy) / self.fy
        xu, yu = xd.copy(), yd.copy()
        for _ in range(self.max_iterations):
            radial = 1.0 + self.k1 * (xu * xu + yu * yu)
            radial = np.maximum(radial, 1e-6)
            xu, yu = xd / radial, yd / radial
        ideal_x = (self.cx + self.fx * xu).astype(np.float32)
        ideal_y = (self.cy + self.fy * yu).astype(np.float32)
        self._distorted_to_ideal_map = (ideal_x, ideal_y)

        # For each ideal output pixel, find the corresponding distorted source.
        u = (x_px - self.cx) / self.fx
        v = (y_px - self.cy) / self.fy
        radial = 1.0 + self.k1 * (u * u + v * v)
        distorted_x = (self.cx + self.fx * u * radial).astype(np.float32)
        distorted_y = (self.cy + self.fy * v * radial).astype(np.float32)
        self._ideal_to_distorted_map = (distorted_x, distorted_y)
