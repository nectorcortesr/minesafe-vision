"""Replay session and orchestration of independent perception stages."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter_ns

from minesafe.replay.config import ReplayConfig, load_config
from minesafe.perception.detector import SimulatedDetector
from minesafe.replay.frame_source import SyntheticMineFrameSource
from minesafe.geometry.polygon import evaluate_detection
from minesafe.domain.models import ProcessedFrame
from minesafe.visualization.scene import MineSafetyVisualizer


class ReplaySession:
    """Own replay state and reload the zone from YAML whenever reset is called."""

    def __init__(self, config_path: str | Path, missing_frame_override: int | None = None) -> None:
        self.config_path = Path(config_path)
        self.missing_frame_override = missing_frame_override
        self.reset()

    def reset(self) -> None:
        self.config, missing_frame = load_config(self.config_path, self.missing_frame_override)
        self.source = SyntheticMineFrameSource(self.config.width, self.config.height)
        self.detector = SimulatedDetector(self.config, missing_frame=missing_frame)
        self.visualizer = MineSafetyVisualizer(self.config.width, self.config.height, self.config.zone_name)
        self.vertices_px = self.config.vertices_px
        self.next_index = 0

    def process(self, frame_index: int) -> ProcessedFrame:
        frame = self.source.read(frame_index)
        detection = self.detector.detect(frame_index)
        rule_started_ns = perf_counter_ns()
        status = evaluate_detection(detection, self.vertices_px)
        rule_latency_ms = (perf_counter_ns() - rule_started_ns) / 1_000_000.0
        video_time_s = frame_index / self.config.fps
        annotated, overlay_latency_ms = self.visualizer.render(
            frame_bgr=frame,
            frame_index=frame_index,
            total_frames=self.config.frames,
            video_time_s=video_time_s,
            vertices_px=self.vertices_px,
            detection=detection,
            status=status,
            rule_latency_ms=rule_latency_ms,
        )
        self.next_index = frame_index + 1
        return ProcessedFrame(
            frame_index=frame_index,
            video_time_s=video_time_s,
            image_bgr=annotated,
            detection=detection,
            status=status,
            rule_latency_ms=rule_latency_ms,
            overlay_latency_ms=overlay_latency_ms,
        )
