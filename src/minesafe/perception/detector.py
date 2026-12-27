"""Simulated pedestrian detection and fixed-identity tracking hypothesis."""

from __future__ import annotations

from minesafe.replay.config import ReplayConfig
from minesafe.domain.models import Detection
from minesafe.replay.scenario import pedestrian_footpoint


class SimulatedDetector:
    """Return a deterministic person hypothesis, optionally dropping one frame."""

    def __init__(self, config: ReplayConfig, missing_frame: int | None = None) -> None:
        self.track_id = config.track_id
        self.missing_frame = missing_frame

    def detect(self, frame_index: int) -> Detection | None:
        if frame_index == self.missing_frame:
            return None
        x, y = pedestrian_footpoint(frame_index)
        return Detection(
            track_id=self.track_id,
            class_name="person",
            confidence=0.98,
            bbox_xyxy=(x - 8, y - 42, x + 8, y),
            footpoint_px=(x, y),
        )
