"""Image-only HSV component detector and geometric shape filter for Detection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from minesafe.perception.synthetic_detections import Box


@dataclass(frozen=True)
class HSVDetectorConfig:
    hsv_lower: tuple[int, int, int]
    hsv_upper: tuple[int, int, int]
    min_component_area_px: int


class HSVComponentDetector:
    """Propose boxes from an image; this class never receives annotations."""

    def __init__(self, config: HSVDetectorConfig) -> None:
        self.config = config

    def mask(self, image_bgr: np.ndarray) -> np.ndarray:
        image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        lower = np.asarray(self.config.hsv_lower, dtype=np.uint8)
        upper = np.asarray(self.config.hsv_upper, dtype=np.uint8)
        return cv2.inRange(image_hsv, lower, upper)

    def propose(self, image_bgr: np.ndarray) -> tuple[list[Box], np.ndarray]:
        mask = self.mask(image_bgr)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes: list[Box] = []
        for component_index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[component_index])
            if area >= self.config.min_component_area_px:
                boxes.append((x, y, x + width, y + height))
        boxes.sort(key=lambda box: (box[1], box[0], box[3], box[2]))
        return boxes, mask


def height_width_ratio(box: Box) -> float:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    return float("inf") if width <= 0 else height / width


def filter_by_shape(boxes: list[Box], minimum_height_width_ratio: float) -> list[Box]:
    return [box for box in boxes if height_width_ratio(box) >= minimum_height_width_ratio]
