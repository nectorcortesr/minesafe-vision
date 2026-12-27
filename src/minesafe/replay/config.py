"""Configuration loading for the synthetic replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ReplayConfig:
    width: int
    height: int
    fps: int
    frames: int
    zone_name: str
    vertices_px: tuple[tuple[float, float], ...]
    track_id: int


def load_config(path: str | Path, missing_frame_override: int | None = None) -> tuple[ReplayConfig, int | None]:
    """Read replay settings from YAML and validate the values used by synthetic scene replay."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}

    video = data.get("video", {})
    zone = data.get("zone", {})
    detection = data.get("detection", {})
    vertices = tuple((float(point[0]), float(point[1])) for point in zone.get("vertices_px", []))
    if len(vertices) < 3:
        raise ValueError("zone.vertices_px must contain at least three points")

    replay_config = ReplayConfig(
        width=int(video.get("width", 640)),
        height=int(video.get("height", 360)),
        fps=int(video.get("fps", 20)),
        frames=int(video.get("frames", 60)),
        zone_name=str(zone.get("name", "Exclusion zone")),
        vertices_px=vertices,
        track_id=int(detection.get("track_id", 1)),
    )
    if replay_config.width <= 0 or replay_config.height <= 0 or replay_config.fps <= 0 or replay_config.frames <= 0:
        raise ValueError("video width, height, fps, and frames must be positive")

    missing_frame = missing_frame_override
    if missing_frame is None:
        configured_missing = detection.get("missing_frame")
        missing_frame = None if configured_missing is None else int(configured_missing)
    return replay_config, missing_frame
