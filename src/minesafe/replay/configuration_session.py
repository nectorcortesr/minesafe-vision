"""Validated live reload and replay state for Configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.temporal_events import PolicyResult, StreamingTemporalRule, score_policy
from minesafe.replay.event_fixture import EventConfig, build_rule_input


@dataclass(frozen=True)
class ReplaySettings:
    clip_id: str
    source_config: str
    frames: int
    fps: int
    time_base_s: float
    confirmation_frames: int


def _positive_integer(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("rule.confirmation_frames must be a positive integer")
    return value


def load_replay_settings(path: str | Path) -> ReplaySettings:
    with Path(path).open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    rule = data.get("rule", {})
    frames = int(replay.get("frames", 60))
    fps = int(replay.get("fps", 20))
    time_base = float(replay.get("time_base_s", 0.0))
    if frames <= 0 or fps <= 0 or time_base < 0:
        raise ValueError("replay frames/fps must be positive and time_base_s non-negative")
    return ReplaySettings(
        clip_id=str(replay.get("clip_id", "event-synthetic-state-fixture-v1")),
        source_config=str(replay.get("source_config", "evaluation/event_benchmark.yaml")),
        frames=frames,
        fps=fps,
        time_base_s=time_base,
        confirmation_frames=_positive_integer(rule.get("confirmation_frames")),
    )


class ReplayConfigurationSession:
    """Keeps effective config and clean temporal outputs for one live session."""

    def __init__(self, settings: ReplaySettings, source_config: EventConfig, config_path: str | Path | None = None) -> None:
        if (settings.frames, settings.fps) != (source_config.frames, source_config.fps):
            raise ValueError("Configuration and Event source configs must use identical frame count and fps")
        self.settings = settings
        self.source_config = source_config
        self.config_path = Path(config_path) if config_path is not None else None
        self.rule_states = build_rule_input(source_config)
        self.frame_index = 0
        self.last_error: str | None = None
        self.run_number = 0
        self.event_config = source_config
        self.result: PolicyResult
        self.rule_timeline = ()
        self._start_run(settings.confirmation_frames)

    @property
    def active_n(self) -> int:
        return self.settings.confirmation_frames

    @property
    def results(self) -> dict[int, PolicyResult]:
        return {self.active_n: self.result}

    def _start_run(self, confirmation_frames: int) -> None:
        # A fresh streaming rule means no consecutive-frame count or active
        # alert state crosses a configuration/replay boundary.
        machine = StreamingTemporalRule(confirmation_frames)
        for index, state in enumerate(self.rule_states):
            machine.update(index, state)
        alerts, indications, timeline = machine.finish()
        self.rule_timeline = tuple(timeline)
        self.event_config = replace(self.source_config, confirmation_frames=(confirmation_frames,))
        self.result = score_policy(
            self.rule_states,
            self.source_config.references,
            confirmation_frames,
            self.source_config.fps,
            self.source_config.temporal_iou_threshold,
        )
        if (
            tuple(alerts) != self.result.alerts
            or tuple(indications) != self.result.indications
            or tuple(timeline) != self.result.timeline
        ):
            raise AssertionError("Configuration live replay diverged from the Event event entry point")
        self.run_number += 1
        self.frame_index = 0

    def set_frame(self, frame_index: int) -> None:
        if not 0 <= frame_index < self.settings.frames:
            raise IndexError("Configuration replay frame is outside the clip")
        self.frame_index = frame_index

    def apply_confirmation_frames(self, value: Any) -> bool:
        try:
            confirmation_frames = _positive_integer(value)
        except ValueError as error:
            self.last_error = str(error)
            return False
        self.settings = replace(self.settings, confirmation_frames=confirmation_frames)
        self.last_error = None
        self._start_run(confirmation_frames)
        return True

    def reload_from_file(self, path: str | Path) -> bool:
        try:
            candidate = load_replay_settings(path)
            if (candidate.frames, candidate.fps, candidate.clip_id) != (
                self.settings.frames, self.settings.fps, self.settings.clip_id
            ):
                raise ValueError("reloaded clip id, frame count, and fps must match the active replay")
            if candidate.source_config != self.settings.source_config:
                raise ValueError("reloaded source_config must match the active replay")
        except (OSError, ValueError, yaml.YAMLError) as error:
            self.last_error = str(error)
            return False
        self.settings = candidate
        self.last_error = None
        self._start_run(candidate.confirmation_frames)
        return True

    def restart(self) -> None:
        self.last_error = None
        self._start_run(self.active_n)

