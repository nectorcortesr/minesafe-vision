"""Headless MP4 and per-frame CSV export."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from minesafe.domain.models import ProcessedFrame
from minesafe.replay.pipeline import ReplaySession


CSV_FIELDS = (
    "frame",
    "video_time_s",
    "x_px",
    "y_px",
    "status",
    "rule_latency_ms",
    "overlay_latency_ms",
    "stage_latency_ms",
    "track_id",
    "class_name",
    "confidence",
)


def _csv_row(result: ProcessedFrame) -> dict[str, str | int]:
    detection = result.detection
    return {
        "frame": result.frame_index,
        "video_time_s": f"{result.video_time_s:.3f}",
        "x_px": "" if detection is None else detection.footpoint_px[0],
        "y_px": "" if detection is None else detection.footpoint_px[1],
        "status": result.status.value,
        "rule_latency_ms": f"{result.rule_latency_ms:.6f}",
        "overlay_latency_ms": f"{result.overlay_latency_ms:.6f}",
        "stage_latency_ms": f"{result.stage_latency_ms:.6f}",
        "track_id": "" if detection is None else detection.track_id,
        "class_name": "" if detection is None else detection.class_name,
        "confidence": "" if detection is None else f"{detection.confidence:.3f}",
    }


def export_replay(
    session: ReplaySession,
    video_path: str | Path,
    csv_path: str | Path,
) -> list[ProcessedFrame]:
    video_path = Path(video_path)
    csv_path = Path(csv_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, session.config.fps, (session.config.width, session.config.height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {video_path}")

    results: list[ProcessedFrame] = []
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            csv_writer.writeheader()
            for frame_index in range(session.config.frames):
                result = session.process(frame_index)
                results.append(result)
                # Rule and overlay clocks have stopped before either file write.
                writer.write(result.image_bgr)
                csv_writer.writerow(_csv_row(result))
    finally:
        writer.release()
    return results
