"""Aspect-preserving image-space transforms for Resize letterbox views."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxTransform:
    """Map source-image pixel coordinates into a centered output canvas."""

    source_width: int
    source_height: int
    canvas_width: int
    canvas_height: int
    scale: float
    offset_x: float
    offset_y: float

    @classmethod
    def fit(
        cls,
        source_size: tuple[int, int],
        canvas_size: tuple[int, int],
    ) -> "LetterboxTransform":
        source_width, source_height = source_size
        canvas_width, canvas_height = canvas_size
        if min(source_width, source_height, canvas_width, canvas_height) <= 0:
            raise ValueError("Source and canvas dimensions must be positive")
        scale = min(canvas_width / source_width, canvas_height / source_height)
        content_width = source_width * scale
        content_height = source_height * scale
        return cls(
            source_width=source_width,
            source_height=source_height,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            scale=scale,
            offset_x=(canvas_width - content_width) / 2.0,
            offset_y=(canvas_height - content_height) / 2.0,
        )

    @property
    def source_size(self) -> tuple[int, int]:
        return self.source_width, self.source_height

    @property
    def canvas_size(self) -> tuple[int, int]:
        return self.canvas_width, self.canvas_height

    @property
    def offset_px(self) -> tuple[float, float]:
        return self.offset_x, self.offset_y

    def forward_point(self, point_px: tuple[float, float]) -> tuple[float, float]:
        """Map a source pixel coordinate without rounding."""
        x, y = point_px
        return x * self.scale + self.offset_x, y * self.scale + self.offset_y

    def inverse_point(self, point_px: tuple[float, float]) -> tuple[float, float]:
        """Map an output-canvas point back to continuous source coordinates."""
        x, y = point_px
        return (x - self.offset_x) / self.scale, (y - self.offset_y) / self.scale

    def forward_polygon(
        self,
        vertices_px: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    ) -> tuple[tuple[float, float], ...]:
        return tuple(self.forward_point(vertex) for vertex in vertices_px)

    def render_image(self, image_bgr: np.ndarray, fill_bgr: tuple[int, int, int] = (12, 17, 20)) -> np.ndarray:
        """Resize the source into a letterboxed canvas; round only for raster placement."""
        if image_bgr.shape[1] != self.source_width or image_bgr.shape[0] != self.source_height:
            raise ValueError("Image dimensions do not match the transform source size")
        content_width = max(1, int(round(self.source_width * self.scale)))
        content_height = max(1, int(round(self.source_height * self.scale)))
        interpolation = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_bgr, (content_width, content_height), interpolation=interpolation)
        canvas = np.full((self.canvas_height, self.canvas_width, 3), fill_bgr, dtype=np.uint8)
        left = int(round(self.offset_x))
        top = int(round(self.offset_y))
        right = min(self.canvas_width, left + content_width)
        bottom = min(self.canvas_height, top + content_height)
        canvas[top:bottom, left:right] = resized[: bottom - top, : right - left]
        return canvas
