"""Deterministic OpenCV frame source for a small synthetic mine scene."""

from __future__ import annotations

import cv2
import numpy as np

from minesafe.replay.scenario import pedestrian_footpoint


class SyntheticMineFrameSource:
    """Render a 640x360 mine haul road with a truck and a walking pedestrian."""

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.width = width
        self.height = height

    def read(
        self,
        frame_index: int,
        pedestrian_footpoint_px: tuple[int, int] | None = None,
    ) -> np.ndarray:
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Dusty evening sky and layered mine ridges.
        for y in range(155):
            blend = y / 155.0
            color = (
                int(104 - 24 * blend),
                int(119 - 31 * blend),
                int(131 - 35 * blend),
            )
            image[y, :] = color
        cv2.fillPoly(image, [np.array([[0, 150], [70, 105], [150, 145], [245, 92], [340, 148], [470, 100], [640, 145], [640, 205], [0, 205]], np.int32)], (72, 83, 91))
        cv2.fillPoly(image, [np.array([[0, 174], [115, 132], [214, 176], [356, 126], [500, 173], [640, 139], [640, 225], [0, 225]], np.int32)], (59, 69, 76))

        # Ground and haul road.
        image[155:, :] = np.maximum(image[155:, :], np.array([42, 54, 62], dtype=np.uint8))
        cv2.fillPoly(image, [np.array([[190, 153], [475, 153], [640, 360], [0, 360]], np.int32)], (49, 62, 70))
        cv2.fillPoly(image, [np.array([[265, 155], [405, 155], [570, 360], [70, 360]], np.int32)], (61, 73, 78))
        cv2.line(image, (330, 165), (320, 355), (118, 126, 126), 2, cv2.LINE_AA)
        cv2.line(image, (338, 165), (365, 355), (98, 109, 112), 1, cv2.LINE_AA)
        cv2.circle(image, (270, 320), 2, (139, 133, 110), -1)
        cv2.circle(image, (420, 300), 3, (130, 124, 105), -1)

        self._draw_truck(image)
        footpoint = pedestrian_footpoint_px or pedestrian_footpoint(frame_index)
        self._draw_pedestrian(image, *footpoint)
        return image

    @staticmethod
    def _draw_truck(image: np.ndarray) -> None:
        # A haul truck stays in the background as scene context.
        cv2.ellipse(image, (491, 258), (83, 12), 0, 0, 360, (30, 34, 37), -1, cv2.LINE_AA)
        cv2.fillPoly(image, [np.array([[422, 180], [529, 180], [548, 216], [426, 216]], np.int32)], (36, 87, 125))
        cv2.rectangle(image, (434, 211), (554, 250), (34, 112, 158), -1)
        cv2.rectangle(image, (434, 211), (554, 218), (65, 142, 183), -1)
        cv2.fillPoly(image, [np.array([[554, 212], [583, 223], [583, 251], [554, 250]], np.int32)], (30, 90, 135))
        cv2.rectangle(image, (397, 215), (432, 249), (31, 94, 139), -1)
        cv2.rectangle(image, (400, 220), (426, 234), (128, 158, 166), -1)
        cv2.line(image, (404, 219), (404, 235), (49, 74, 85), 2)
        cv2.line(image, (423, 219), (423, 235), (49, 74, 85), 2)
        for center in ((424, 250), (471, 251), (546, 251), (579, 250)):
            cv2.circle(image, center, 13, (25, 29, 32), -1, cv2.LINE_AA)
            cv2.circle(image, center, 6, (90, 98, 101), -1, cv2.LINE_AA)
            cv2.circle(image, center, 2, (154, 151, 135), -1, cv2.LINE_AA)
        cv2.line(image, (436, 203), (530, 203), (181, 141, 57), 3, cv2.LINE_AA)

    @staticmethod
    def _draw_pedestrian(image: np.ndarray, foot_x: int, foot_y: int) -> None:
        # The pixel location is the bottom-center support point used by the rule.
        cv2.ellipse(image, (foot_x, foot_y + 1), (11, 3), 0, 0, 360, (26, 31, 34), -1, cv2.LINE_AA)
        cv2.line(image, (foot_x - 3, foot_y - 15), (foot_x - 5, foot_y - 2), (29, 38, 43), 5, cv2.LINE_AA)
        cv2.line(image, (foot_x + 3, foot_y - 15), (foot_x + 5, foot_y - 2), (29, 38, 43), 5, cv2.LINE_AA)
        cv2.line(image, (foot_x - 4, foot_y - 2), (foot_x - 9, foot_y), (17, 21, 24), 3, cv2.LINE_AA)
        cv2.line(image, (foot_x + 5, foot_y - 2), (foot_x + 10, foot_y), (17, 21, 24), 3, cv2.LINE_AA)
        cv2.ellipse(image, (foot_x, foot_y - 25), (7, 12), 0, 0, 360, (24, 110, 170), -1, cv2.LINE_AA)
        cv2.line(image, (foot_x - 4, foot_y - 31), (foot_x - 10, foot_y - 21), (28, 38, 42), 3, cv2.LINE_AA)
        cv2.line(image, (foot_x + 4, foot_y - 31), (foot_x + 10, foot_y - 23), (28, 38, 42), 3, cv2.LINE_AA)
        cv2.circle(image, (foot_x, foot_y - 40), 5, (45, 161, 220), -1, cv2.LINE_AA)
        cv2.ellipse(image, (foot_x, foot_y - 44), (7, 2), 0, 0, 360, (54, 176, 231), -1, cv2.LINE_AA)
