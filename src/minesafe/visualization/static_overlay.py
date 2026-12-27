"""Baseline drawing and reusable fixed-geometry overlay cache for Profiling."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import cv2
import numpy as np


Point = tuple[float, float]
OverlayKey = tuple[int, int, tuple[Point, ...], int]


def _draw_fixed_geometry(image: np.ndarray, polygon: tuple[Point, ...], grid_spacing_px: int) -> None:
    height, width = image.shape[:2]
    grid_color = (108, 114, 113)
    for x in range(0, width, grid_spacing_px):
        cv2.line(image, (x, 0), (x, height - 1), grid_color, 1, cv2.LINE_8)
    for y in range(0, height, grid_spacing_px):
        cv2.line(image, (0, y), (width - 1, y), grid_color, 1, cv2.LINE_8)
    points = np.rint(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.polylines(image, [points], True, (50, 83, 243), 2, cv2.LINE_8)


def _draw_zone_label(image: np.ndarray, polygon: tuple[Point, ...]) -> None:
    """Draw text on the destination: some OpenCV versions blend text edges."""
    points = np.rint(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.putText(image, "EXCLUSION ZONE", (int(points[0, 0]), max(18, int(points[0, 1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (85, 127, 247), 1, cv2.LINE_8)


@dataclass(frozen=True)
class CachePreparation:
    elapsed_ms: float
    rebuilt: bool


class FixedOverlayCache:
    """Cache sparse fixed-layer pixels, invalidated by size or polygon edits."""

    def __init__(self) -> None:
        self.key: OverlayKey | None = None
        self.layer: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.rebuild_count = 0

    def prepare(
        self,
        width: int,
        height: int,
        polygon: tuple[Point, ...],
        grid_spacing_px: int,
    ) -> CachePreparation:
        key: OverlayKey = (width, height, tuple(polygon), grid_spacing_px)
        started_ns = perf_counter_ns()
        if key == self.key and self.layer is not None and self.mask is not None:
            return CachePreparation((perf_counter_ns() - started_ns) / 1_000_000.0, False)
        if width <= 0 or height <= 0 or grid_spacing_px <= 0 or len(polygon) < 3:
            raise ValueError("Overlay dimensions, grid spacing, and polygon are invalid")
        layer = np.zeros((height, width, 3), dtype=np.uint8)
        _draw_fixed_geometry(layer, polygon, grid_spacing_px)
        mask = np.any(layer != 0, axis=2).astype(np.uint8) * 255
        self.key = key
        self.layer = layer
        self.mask = mask
        self.rebuild_count += 1
        return CachePreparation((perf_counter_ns() - started_ns) / 1_000_000.0, True)

    def invalidate(self) -> None:
        self.key = None
        self.layer = None
        self.mask = None

    def compose(self, source_frame: np.ndarray) -> np.ndarray:
        if self.layer is None or self.mask is None:
            raise RuntimeError("Fixed overlay cache is not prepared")
        if source_frame.shape != self.layer.shape:
            raise ValueError("Fixed overlay cache does not match source frame resolution")
        image = source_frame.copy()
        cv2.copyTo(self.layer, self.mask, image)
        return image


def compose_base(source_frame: np.ndarray, polygon: tuple[Point, ...], grid_spacing_px: int) -> np.ndarray:
    image = source_frame.copy()
    _draw_fixed_geometry(image, polygon, grid_spacing_px)
    _draw_zone_label(image, polygon)
    return image


def compose_cached(source_frame: np.ndarray, cache: FixedOverlayCache) -> np.ndarray:
    image = cache.compose(source_frame)
    if cache.key is None:
        raise RuntimeError("Fixed overlay cache is not prepared")
    _draw_zone_label(image, cache.key[2])
    return image

