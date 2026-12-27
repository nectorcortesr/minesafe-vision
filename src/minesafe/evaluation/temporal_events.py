"""Temporal alert confirmation, interruption, and event-level evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from minesafe.evaluation.zone_states import ZoneState
from minesafe.replay.event_fixture import EventConfig, ReferenceEvent


@dataclass(frozen=True)
class AlertEvent:
    alert_id: str
    first_indication_frame: int
    confirmation_frame: int
    start_frame: int
    end_frame: int
    interrupted: bool
    close_reason: str


@dataclass(frozen=True)
class IndicationRun:
    first_indication_frame: int
    end_frame: int
    confirmation_frame: int | None
    interrupted_by: str


@dataclass(frozen=True)
class AlertFrame:
    frame_index: int
    input_state: ZoneState
    first_indication: bool
    confirmation: bool
    alert_active: bool
    alert_id: str | None


@dataclass(frozen=True)
class TemporalIouMatch:
    alert_id: str
    reference_id: str
    iou: float


@dataclass(frozen=True)
class PolicyResult:
    confirmation_frames: int
    alerts: tuple[AlertEvent, ...]
    indications: tuple[IndicationRun, ...]
    timeline: tuple[AlertFrame, ...]
    matches: tuple[TemporalIouMatch, ...]
    false_positive_alert_ids: tuple[str, ...]
    missed_reference_ids: tuple[str, ...]
    precision: float
    recall: float
    observable_frames: int
    observable_coverage: float
    mean_confirmation_delay_s: float | None
    delays_s: tuple[float, ...]


class StreamingTemporalRule:
    """Incremental Event rule. Reset it at each replay boundary."""

    def __init__(self, confirmation_frames: int) -> None:
        if confirmation_frames <= 0:
            raise ValueError("confirmation_frames must be positive")
        self.confirmation_frames = confirmation_frames
        self.reset()

    def reset(self) -> None:
        self.alerts: list[AlertEvent] = []
        self.indications: list[IndicationRun] = []
        self.timeline: list[AlertFrame] = []
        self.run_start: int | None = None
        self.run_count = 0
        self.run_confirmation: int | None = None
        self.active_alert: AlertEvent | None = None
        self._finished = False

    def _finish_run(self, end: int, reason: str) -> None:
        if self.run_start is not None:
            self.indications.append(
                IndicationRun(self.run_start, end, self.run_confirmation, reason)
            )
        self.run_start = None
        self.run_count = 0
        self.run_confirmation = None

    def update(self, frame_index: int, state: ZoneState) -> AlertFrame:
        """Consume one state and return this frame's alert decision."""
        if self._finished:
            raise RuntimeError("Cannot update a finished temporal rule; reset it first")
        if frame_index != len(self.timeline):
            raise ValueError("Temporal rule frames must be contiguous and start at zero")
        first_indication = state == ZoneState.INSIDE and self.run_start is None
        confirmed = False
        if state == ZoneState.INSIDE:
            if self.run_start is None:
                self.run_start = frame_index
                self.run_count = 0
            self.run_count += 1
            if self.run_count >= self.confirmation_frames and self.active_alert is None:
                self.run_confirmation = frame_index
                self.active_alert = AlertEvent(
                    alert_id=f"A{len(self.alerts) + 1:03d}",
                    first_indication_frame=self.run_start,
                    confirmation_frame=frame_index,
                    start_frame=frame_index,
                    end_frame=frame_index + 1,
                    interrupted=False,
                    close_reason="end_of_replay",
                )
                self.alerts.append(self.active_alert)
                confirmed = True
        elif state == ZoneState.OUTSIDE:
            if self.active_alert is not None:
                closed = AlertEvent(
                    **{**self.active_alert.__dict__, "end_frame": frame_index, "close_reason": "outside"}
                )
                self.alerts[-1] = closed
                self.active_alert = None
            self._finish_run(frame_index, "outside")
        elif state in {ZoneState.UNCERTAIN, ZoneState.NOT_OBSERVED}:
            reason = state.value.lower()
            if self.active_alert is not None:
                closed = AlertEvent(
                    **{
                        **self.active_alert.__dict__,
                        "end_frame": frame_index,
                        "interrupted": True,
                        "close_reason": reason,
                    }
                )
                self.alerts[-1] = closed
                self.active_alert = None
            self._finish_run(frame_index, reason)
        else:
            raise ValueError(f"Unsupported Uncertainty zone state: {state}")
        record = AlertFrame(
            frame_index=frame_index,
            input_state=state,
            first_indication=first_indication,
            confirmation=confirmed,
            alert_active=self.active_alert is not None,
            alert_id=self.active_alert.alert_id if self.active_alert is not None else None,
        )
        self.timeline.append(record)
        return record

    def finish(self) -> tuple[list[AlertEvent], list[IndicationRun], list[AlertFrame]]:
        """Close replay-open evidence at its time boundary, not as an exit."""
        if not self._finished:
            end_frame = len(self.timeline)
            if self.active_alert is not None:
                closed = AlertEvent(
                    **{
                        **self.active_alert.__dict__,
                        "end_frame": end_frame,
                        "close_reason": "end_of_replay",
                    }
                )
                self.alerts[-1] = closed
                self.active_alert = None
            self._finish_run(end_frame, "end_of_replay")
            self._finished = True
        return self.alerts, self.indications, self.timeline


def extract_alerts(states: list[ZoneState], confirmation_frames: int) -> tuple[list[AlertEvent], list[IndicationRun], list[AlertFrame]]:
    """Open on confirmation; interruption never implies a physical OUTSIDE."""
    machine = StreamingTemporalRule(confirmation_frames)
    for index, state in enumerate(states):
        machine.update(index, state)
    return machine.finish()


def temporal_iou(first: tuple[int, int], second: tuple[int, int]) -> float:
    """IoU for half-open frame intervals [start, end)."""
    a0, a1 = first
    b0, b1 = second
    if a1 <= a0 or b1 <= b0:
        return 0.0
    intersection = max(0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - intersection
    return intersection / union if union else 0.0


def match_events(
    alerts: tuple[AlertEvent, ...] | list[AlertEvent],
    references: tuple[ReferenceEvent, ...] | list[ReferenceEvent],
    iou_threshold: float,
) -> tuple[TemporalIouMatch, ...]:
    """Greedy maximum-IoU one-to-one assignment with stable tie-breaking."""
    candidates: list[tuple[float, str, str]] = []
    for alert in alerts:
        for reference in references:
            score = temporal_iou(
                (alert.start_frame, alert.end_frame),
                (reference.start_frame, reference.end_frame),
            )
            if score >= iou_threshold:
                candidates.append((score, alert.alert_id, reference.event_id))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_alerts: set[str] = set()
    used_references: set[str] = set()
    matches: list[TemporalIouMatch] = []
    for score, alert_id, reference_id in candidates:
        if alert_id in used_alerts or reference_id in used_references:
            continue
        used_alerts.add(alert_id)
        used_references.add(reference_id)
        matches.append(TemporalIouMatch(alert_id, reference_id, score))
    return tuple(matches)


def score_policy(
    states: list[ZoneState],
    references: tuple[ReferenceEvent, ...],
    confirmation_frames: int,
    fps: int,
    temporal_iou_threshold: float,
) -> PolicyResult:
    alerts, indications, timeline = extract_alerts(states, confirmation_frames)
    matches = match_events(alerts, references, temporal_iou_threshold)
    matched_alerts = {match.alert_id for match in matches}
    matched_references = {match.reference_id for match in matches}
    false_positives = tuple(alert.alert_id for alert in alerts if alert.alert_id not in matched_alerts)
    missed = tuple(ref.event_id for ref in references if ref.event_id not in matched_references)
    alert_by_id = {alert.alert_id: alert for alert in alerts}
    reference_by_id = {reference.event_id: reference for reference in references}
    delays = tuple(
        max(0, alert_by_id[match.alert_id].confirmation_frame - reference_by_id[match.reference_id].start_frame) / fps
        for match in matches
    )
    observable = sum(state != ZoneState.NOT_OBSERVED for state in states)
    return PolicyResult(
        confirmation_frames=confirmation_frames,
        alerts=tuple(alerts),
        indications=tuple(indications),
        timeline=tuple(timeline),
        matches=matches,
        false_positive_alert_ids=false_positives,
        missed_reference_ids=missed,
        precision=len(matches) / len(alerts) if alerts else 0.0,
        recall=len(matches) / len(references) if references else 0.0,
        observable_frames=observable,
        observable_coverage=observable / len(states) if states else 0.0,
        mean_confirmation_delay_s=sum(delays) / len(delays) if delays else None,
        delays_s=delays,
    )


def evaluate_all_policies(config: EventConfig, states: list[ZoneState]) -> dict[int, PolicyResult]:
    if len(states) != config.frames:
        raise ValueError("Event state input length does not match the configured replay")
    return {
        required: score_policy(
            states, config.references, required, config.fps, config.temporal_iou_threshold
        )
        for required in config.confirmation_frames
    }


def write_state_stream_csv(path: str | Path, config: EventConfig, rule_states: list[ZoneState], results: dict[int, PolicyResult]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "frame", "timestamp_s", "reference_state", "rule_input_state",
        "first_indication_n1", "confirmation_n1", "alert_active_n1",
        "first_indication_n2", "confirmation_n2", "alert_active_n2",
        "first_indication_n3", "confirmation_n3", "alert_active_n3",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        from minesafe.replay.event_fixture import build_reference_states
        references = build_reference_states(config)
        for frame in range(config.frames):
            record: dict[str, object] = {
                "frame": frame,
                "timestamp_s": f"{frame/config.fps:.3f}",
                "reference_state": references[frame].value,
                "rule_input_state": rule_states[frame].value,
            }
            for count in (1, 2, 3):
                if count not in results:
                    continue
                item = results[count].timeline[frame]
                record[f"first_indication_n{count}"] = item.first_indication
                record[f"confirmation_n{count}"] = item.confirmation
                record[f"alert_active_n{count}"] = item.alert_active
            writer.writerow(record)


def write_event_csv(path: str | Path, config: EventConfig, results: dict[int, PolicyResult]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "row_type", "policy_n", "alert_id", "reference_id", "first_indication_frame",
        "confirmation_frame", "start_frame", "end_frame_exclusive", "start_time_s",
        "end_time_s", "duration_s", "temporal_iou", "interrupted", "close_reason",
        "unconfirmed_reason", "tp", "fp", "fn", "precision", "recall",
        "observable_frames", "observable_coverage", "confirmation_delay_s",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for n, result in sorted(results.items()):
            match_by_alert = {match.alert_id: match for match in result.matches}
            alert_by_id = {alert.alert_id: alert for alert in result.alerts}
            match_by_reference = {match.reference_id: match for match in result.matches}
            summary = {
                "policy_n": n,
                "tp": len(result.matches),
                "fp": len(result.false_positive_alert_ids),
                "fn": len(result.missed_reference_ids),
                "precision": f"{result.precision:.6f}",
                "recall": f"{result.recall:.6f}",
                "observable_frames": result.observable_frames,
                "observable_coverage": f"{result.observable_coverage:.6f}",
            }
            for alert in result.alerts:
                match = match_by_alert.get(alert.alert_id)
                duration = max(0, alert.end_frame - alert.start_frame) / config.fps
                delay = None
                if match is not None:
                    reference = next(ref for ref in config.references if ref.event_id == match.reference_id)
                    delay = max(0, alert.confirmation_frame - reference.start_frame) / config.fps
                writer.writerow(
                    {
                        **summary,
                        "row_type": "ALERT_MATCH" if match else "ALERT_FALSE_POSITIVE",
                        "alert_id": alert.alert_id,
                        "reference_id": match.reference_id if match else "",
                        "first_indication_frame": alert.first_indication_frame,
                        "confirmation_frame": alert.confirmation_frame,
                        "start_frame": alert.start_frame,
                        "end_frame_exclusive": alert.end_frame,
                        "start_time_s": f"{alert.start_frame/config.fps:.3f}",
                        "end_time_s": f"{alert.end_frame/config.fps:.3f}",
                        "duration_s": f"{duration:.3f}",
                        "temporal_iou": f"{match.iou:.6f}" if match else "",
                        "interrupted": alert.interrupted,
                        "close_reason": alert.close_reason,
                        "confirmation_delay_s": "" if delay is None else f"{delay:.3f}",
                    }
                )
            for reference in config.references:
                if reference.event_id not in result.missed_reference_ids:
                    continue
                writer.writerow(
                    {
                        **summary,
                        "row_type": "MISSED_REFERENCE",
                        "reference_id": reference.event_id,
                        "start_frame": reference.start_frame,
                        "end_frame_exclusive": reference.end_frame,
                        "start_time_s": f"{reference.start_frame/config.fps:.3f}",
                        "end_time_s": f"{reference.end_frame/config.fps:.3f}",
                        "duration_s": f"{(reference.end_frame-reference.start_frame)/config.fps:.3f}",
                    }
                )
            for indication in result.indications:
                if indication.confirmation_frame is not None:
                    continue
                writer.writerow(
                    {
                        **summary,
                        "row_type": "UNCONFIRMED_INDICATION",
                        "first_indication_frame": indication.first_indication_frame,
                        "end_frame_exclusive": indication.end_frame,
                        "start_time_s": f"{indication.first_indication_frame/config.fps:.3f}",
                        "end_time_s": f"{indication.end_frame/config.fps:.3f}",
                        "unconfirmed_reason": indication.interrupted_by,
                    }
                )
            for interval in config.not_observed:
                writer.writerow(
                    {
                        **summary,
                        "row_type": "NOT_OBSERVED_INTERVAL",
                        "start_frame": interval.start_frame,
                        "end_frame_exclusive": interval.end_frame,
                        "start_time_s": f"{interval.start_frame/config.fps:.3f}",
                        "end_time_s": f"{interval.end_frame/config.fps:.3f}",
                        "duration_s": f"{(interval.end_frame-interval.start_frame)/config.fps:.3f}",
                    }
                )
