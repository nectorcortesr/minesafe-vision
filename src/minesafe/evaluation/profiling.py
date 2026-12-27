"""Repeated CPU timing experiment for Event decision and overlay stages."""

from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.temporal_events import PolicyResult, StreamingTemporalRule, score_policy
from minesafe.replay.event_fixture import EventConfig, EventReplayFixture, ReferenceEvent, build_rule_input, load_event_config
from minesafe.visualization.static_overlay import FixedOverlayCache, compose_base, compose_cached


Mode = Literal["base", "cached"]
TIMED_COLUMNS = (
    "perception_ms",
    "rule_ms",
    "decision_ms",
    "composition_ms",
    "image_ready_ms",
)


@dataclass(frozen=True)
class ProfilingConfig:
    frames: int
    fps: int
    clip_id: str
    confirmation_frames: int
    budget_ms: float
    batches: int
    replays_per_batch: int
    warmup_replays_per_mode: int
    grid_spacing_px: int
    zone_vertices_px: tuple[tuple[float, float], ...]
    injected_pause_frame: int
    injected_delay_ms: float


@dataclass(frozen=True)
class SyntheticObservation:
    """Known fixture state standing in for an image detector's output."""

    frame_index: int
    state: ZoneState
    source: str = "Event synthetic state fixture (no detector inference)"


@dataclass(frozen=True)
class ProfiledReplay:
    mode: Mode
    rows: list[dict[str, Any]]
    alerts: tuple[Any, ...]
    indications: tuple[Any, ...]
    timeline: tuple[Any, ...]
    composed_frames: list[np.ndarray]
    functional_match: bool


def load_profiling_config(path: str | Path) -> ProfilingConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    profile = data.get("profile", {})
    overlay = data.get("overlay", {})
    fault = data.get("fault_injection", {})
    config = ProfilingConfig(
        frames=int(replay.get("frames", 60)),
        fps=int(replay.get("fps", 20)),
        clip_id=str(replay.get("clip_id", "event-synthetic-state-fixture-v1")),
        confirmation_frames=int(replay.get("confirmation_frames", 2)),
        budget_ms=float(profile.get("budget_ms", 50.0)),
        batches=int(profile.get("batches", 3)),
        replays_per_batch=int(profile.get("replays_per_batch", 5)),
        warmup_replays_per_mode=int(profile.get("warmup_replays_per_mode", 1)),
        grid_spacing_px=int(overlay.get("grid_spacing_px", 32)),
        zone_vertices_px=tuple((float(point[0]), float(point[1])) for point in overlay.get("zone_vertices_px", [])),
        injected_pause_frame=int(fault.get("frame", 10)),
        injected_delay_ms=float(fault.get("delay_ms", 60.0)),
    )
    if min(config.frames, config.fps, config.confirmation_frames, config.batches, config.replays_per_batch) <= 0:
        raise ValueError("Profiling replay and repeat counts must be positive")
    if config.warmup_replays_per_mode < 0 or config.grid_spacing_px <= 0:
        raise ValueError("Profiling warmup count and grid spacing are invalid")
    if config.budget_ms <= 0 or config.injected_delay_ms < 0:
        raise ValueError("Profiling budget must be positive and injected delay non-negative")
    if len(config.zone_vertices_px) < 3:
        raise ValueError("Profiling exclusion polygon must contain at least three vertices")
    if not 0 <= config.injected_pause_frame < config.frames:
        raise ValueError("Profiling fault-injection frame is outside the replay")
    return config


def _draw_dynamic_overlay(
    image: np.ndarray,
    frame_index: int,
    fps: int,
    state: ZoneState,
    alert_active: bool,
    alert_id: str | None,
    first_indication: bool,
    confirmation: bool,
) -> np.ndarray:
    height, width = image.shape[:2]
    cv2.rectangle(image, (10, height - 66), (width - 10, height - 8), (27, 33, 36), -1)
    cv2.putText(image, f"Profiling PROFILER | frame {frame_index:02d} | video t={frame_index/fps:.2f}s", (18, height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (236, 240, 232), 1, cv2.LINE_AA)
    cv2.putText(image, f"fixture state={state.value} | first indication={first_indication} | confirmed={confirmation}", (18, height - 23), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (237, 209, 133), 1, cv2.LINE_AA)
    status_color = (87, 198, 113) if alert_active else (170, 178, 176)
    status_text = f"ALERT {alert_id}" if alert_active and alert_id else "NO ACTIVE ALERT"
    cv2.rectangle(image, (width - 176, 8), (width - 10, 39), (42, 47, 49), -1)
    cv2.putText(image, status_text, (width - 166, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.43, status_color, 1, cv2.LINE_AA)
    return image


def compose_profile_frame(
    source_frame: np.ndarray,
    mode: Mode,
    cache: FixedOverlayCache,
    config: ProfilingConfig,
    decision: Any,
) -> np.ndarray:
    if mode == "base":
        image = compose_base(source_frame, config.zone_vertices_px, config.grid_spacing_px)
    else:
        image = compose_cached(source_frame, cache)
    return _draw_dynamic_overlay(
        image,
        decision.frame_index,
        config.fps,
        decision.input_state,
        decision.alert_active,
        decision.alert_id,
        decision.first_indication,
        decision.confirmation,
    )


def profile_replay(
    mode: Mode,
    batch: int,
    replay_index: int,
    config: ProfilingConfig,
    cache: FixedOverlayCache,
    source_frames: list[np.ndarray],
    states: list[ZoneState],
    expected: PolicyResult,
    injected_pause_frame: int | None = None,
    injected_delay_ms: float = 0.0,
    retain_frames: bool = False,
) -> ProfiledReplay:
    if len(source_frames) != config.frames or len(states) != config.frames:
        raise ValueError("Profiling inputs do not match configured frame count")
    # Temporal state is deliberately created from scratch for every replay.
    rule = StreamingTemporalRule(config.confirmation_frames)
    rows: list[dict[str, Any]] = []
    rendered: list[np.ndarray] = []
    replay_id = f"batch-{batch}-replay-{replay_index}"
    for frame_index, (source_frame, fixture_state) in enumerate(zip(source_frames, states, strict=True)):
        timestamp_s = frame_index / config.fps
        entry_ready_ns = time.perf_counter_ns()

        # Event provides known state hypotheses for this lab. There is no model,
        # detector, sensor acquisition, or upstream queue in this interval.
        observation = SyntheticObservation(frame_index, fixture_state)
        if frame_index == injected_pause_frame and injected_delay_ms > 0:
            time.sleep(injected_delay_ms / 1000.0)
        perception_end_ns = time.perf_counter_ns()

        decision = rule.update(frame_index, observation.state)
        rule_end_ns = time.perf_counter_ns()

        output_frame = compose_profile_frame(source_frame, mode, cache, config, decision)
        visual_ready_ns = time.perf_counter_ns()
        perception_ms = (perception_end_ns - entry_ready_ns) / 1_000_000.0
        rule_ms = (rule_end_ns - perception_end_ns) / 1_000_000.0
        decision_ms = (rule_end_ns - entry_ready_ns) / 1_000_000.0
        composition_ms = (visual_ready_ns - rule_end_ns) / 1_000_000.0
        image_ready_ms = (visual_ready_ns - entry_ready_ns) / 1_000_000.0
        rows.append(
            {
                "mode": mode,
                "batch": batch,
                "replay_id": replay_id,
                "frame": frame_index,
                "timestamp_s": f"{timestamp_s:.3f}",
                "entry_ready_ns": entry_ready_ns,
                "perception_end_ns": perception_end_ns,
                "rule_end_ns": rule_end_ns,
                "visual_ready_ns": visual_ready_ns,
                "perception_ms": perception_ms,
                "rule_ms": rule_ms,
                "decision_ms": decision_ms,
                "composition_ms": composition_ms,
                "image_ready_ms": image_ready_ms,
                "budget_ms": config.budget_ms,
                "over_budget": image_ready_ms > config.budget_ms,
                "injected_delay_ms": injected_delay_ms if frame_index == injected_pause_frame else 0.0,
                "perception_source": observation.source,
                "input_state": observation.state.value,
                "first_indication": decision.first_indication,
                "confirmation": decision.confirmation,
                "alert_active": decision.alert_active,
                "alert_id": decision.alert_id or "",
            }
        )
        if retain_frames:
            rendered.append(output_frame)

    alerts, indications, timeline = rule.finish()
    expected_alerts = tuple(expected.alerts)
    functional_match = (
        tuple(alerts) == expected_alerts
        and tuple(indications) == tuple(expected.indications)
        and tuple(timeline) == tuple(expected.timeline)
    )
    if not functional_match:
        raise AssertionError(f"{mode} replay {replay_id} diverged from Event N={config.confirmation_frames} events")
    return ProfiledReplay(mode, rows, tuple(alerts), tuple(indications), tuple(timeline), rendered, functional_match)


def _percentile(values: list[float], pct: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct)) if values else 0.0


def summarize_rows(rows: list[dict[str, Any]], budget_ms: float) -> dict[str, float | int]:
    summary: dict[str, float | int] = {"samples": len(rows), "over_budget_frames": sum(bool(row["over_budget"]) for row in rows)}
    for column in TIMED_COLUMNS:
        values = [float(row[column]) for row in rows]
        summary[f"{column}_p50"] = _percentile(values, 50)
        summary[f"{column}_p95"] = _percentile(values, 95)
    summary["budget_ms"] = budget_ms
    return summary


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or (list(rows[0]) if rows else [])
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_environment(width: int, height: int, fps: int, frames: int) -> dict[str, Any]:
    processor = platform.processor() or platform.machine() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                processor = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "cpu_model": processor,
        "logical_cpu_count": os.cpu_count(),
        "compute_device": "CPU (OpenCV CPU path; no CUDA inference)",
        "resolution": f"{width}x{height}",
        "fps": fps,
        "frames": frames,
    }

