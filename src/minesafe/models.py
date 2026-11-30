"""Shared data types passed between perception stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ZoneStatus(str, Enum):
    OUTSIDE = "OUTSIDE"
    INSIDE = "INSIDE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Detection:
    track_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    footpoint_px: tuple[int, int]


@dataclass(frozen=True)
class ProcessedFrame:
    frame_index: int
    video_time_s: float
    image_bgr: object
    detection: Detection | None
    status: ZoneStatus
    rule_latency_ms: float
    overlay_latency_ms: float

    @property
    def stage_latency_ms(self) -> float:
        return self.rule_latency_ms + self.overlay_latency_ms
