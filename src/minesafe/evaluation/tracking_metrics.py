"""Reference-side scoring for Tracking; tracker inputs never include these labels."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from minesafe.evaluation.detection_metrics import match_boxes
from minesafe.perception.synthetic_detections import Box
from minesafe.perception.synthetic_tracks import SyntheticTrackingFrame
from minesafe.perception.tracker import TrackingFrame


@dataclass(frozen=True)
class TrackingInputFrame:
    source: SyntheticTrackingFrame
    detections_xyxy: tuple[Box, ...]
    mask: object


@dataclass(frozen=True)
class TrackedPersonRecord:
    scenario: str
    method: str
    frame_index: int
    timestamp_s: float
    person_identity: str
    visible: bool
    expected_footpoint_px: tuple[float, float] | None
    observed_track_id: int | None
    predicted_track_id: int | None
    observed_footpoint_px: tuple[float, float] | None
    predicted_footpoint_px: tuple[float, float] | None
    track_state: str
    association_type: str
    id_switch: bool
    id_switch_reason: str
    expired_track_ids: tuple[int, ...]


@dataclass(frozen=True)
class TrackingScenarioMetrics:
    scenario: str
    method: str
    associated_visible_observations: int
    visible_reference_observations: int
    coverage: float
    id_switches: int
    unobserved_frames: int
    expiration_events: tuple[tuple[int, int], ...]
    records: tuple[TrackedPersonRecord, ...]
    tracking_frames: tuple[TrackingFrame, ...]


def evaluate_tracker_run(
    scenario: str,
    method: str,
    input_frames: list[TrackingInputFrame],
    tracking_frames: list[TrackingFrame],
    reference_iou_threshold: float = 0.5,
) -> TrackingScenarioMetrics:
    if len(input_frames) != len(tracking_frames):
        raise ValueError("Every input frame must have one tracker result")
    last_id_by_identity: dict[str, int] = {}
    expiration_frame_by_id: dict[int, int] = {}
    for tracking_frame in tracking_frames:
        for track_id in tracking_frame.expired_track_ids:
            expiration_frame_by_id[track_id] = tracking_frame.frame_index

    records: list[TrackedPersonRecord] = []
    visible_references = 0
    assigned_visible = 0
    switch_count = 0

    for input_frame, tracking_frame in zip(input_frames, tracking_frames):
        references = input_frame.source.references
        detection_boxes = list(input_frame.detections_xyxy)
        reference_boxes = [ref.bbox_xyxy for ref in references if ref.visible and ref.bbox_xyxy is not None]
        visible_references += len(reference_boxes)
        matched_pairs = match_boxes(
            detection_boxes,
            reference_boxes,
            iou_threshold=reference_iou_threshold,
        )
        reference_to_detection = {
            truth_index: detection_index
            for detection_index, truth_index, _ in matched_pairs
        }
        detection_to_observation = {
            item.detection_index: item for item in tracking_frame.observations
        }
        predictions_by_id = {item.track_id: item for item in tracking_frame.predictions}
        visible_ref_indices = [
            index for index, ref in enumerate(references)
            if ref.visible and ref.bbox_xyxy is not None
        ]
        for ref_index, reference in enumerate(references):
            if reference.visible:
                truth_index = visible_ref_indices.index(ref_index)
                detection_index = reference_to_detection.get(truth_index)
                observation = (
                    detection_to_observation.get(detection_index)
                    if detection_index is not None
                    else None
                )
                observed_id = None if observation is None else observation.track_id
                observed_point = None if observation is None else observation.footpoint_px
                switch = False
                switch_reason = ""
                association_type = "unassigned" if observation is None else observation.association_type
                track_state = "UNASSIGNED" if observation is None else "OBSERVED"
                if observation is not None:
                    assigned_visible += 1
                    previous_id = last_id_by_identity.get(reference.identity)
                    if previous_id is not None and previous_id != observed_id:
                        switch = True
                        switch_count += 1
                        expiry_frame = expiration_frame_by_id.get(previous_id)
                        if expiry_frame is not None and expiry_frame < tracking_frame.frame_index:
                            switch_reason = "new_track_after_expiry"
                        else:
                            switch_reason = "active_track_id_swap"
                    last_id_by_identity[reference.identity] = observed_id
                records.append(
                    TrackedPersonRecord(
                        scenario=scenario,
                        method=method,
                        frame_index=tracking_frame.frame_index,
                        timestamp_s=tracking_frame.timestamp_s,
                        person_identity=reference.identity,
                        visible=True,
                        expected_footpoint_px=reference.footpoint_px,
                        observed_track_id=observed_id,
                        predicted_track_id=None,
                        observed_footpoint_px=observed_point,
                        predicted_footpoint_px=None,
                        track_state=track_state,
                        association_type=association_type,
                        id_switch=switch,
                        id_switch_reason=switch_reason,
                        expired_track_ids=tracking_frame.expired_track_ids,
                    )
                )
            else:
                previous_id = last_id_by_identity.get(reference.identity)
                prediction = None if previous_id is None else predictions_by_id.get(previous_id)
                records.append(
                    TrackedPersonRecord(
                        scenario=scenario,
                        method=method,
                        frame_index=tracking_frame.frame_index,
                        timestamp_s=tracking_frame.timestamp_s,
                        person_identity=reference.identity,
                        visible=False,
                        expected_footpoint_px=None,
                        observed_track_id=None,
                        predicted_track_id=None if prediction is None else prediction.track_id,
                        observed_footpoint_px=None,
                        predicted_footpoint_px=None if prediction is None else prediction.footpoint_px,
                        track_state="NOT_OBSERVED" if prediction is not None else "TRACK_EXPIRED",
                        association_type="prediction_only" if prediction is not None else "none",
                        id_switch=False,
                        id_switch_reason="",
                        expired_track_ids=tracking_frame.expired_track_ids,
                    )
                )

    total_frames = len(input_frames)
    return TrackingScenarioMetrics(
        scenario=scenario,
        method=method,
        associated_visible_observations=assigned_visible,
        visible_reference_observations=visible_references,
        coverage=assigned_visible / visible_references if visible_references else 0.0,
        id_switches=switch_count,
        unobserved_frames=sum(not frame.detections_xyxy for frame in input_frames),
        expiration_events=tuple(
            sorted(
                (frame.frame_index, track_id)
                for frame in tracking_frames
                for track_id in frame.expired_track_ids
            )
        ),
        records=tuple(records),
        tracking_frames=tuple(tracking_frames),
    )


def write_reference_csv(path: str | Path, input_frames: list[TrackingInputFrame]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = ("frame", "timestamp_s", "person_identity", "visibility", "bbox_xyxy_px", "footpoint_x_px", "footpoint_y_px")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame in input_frames:
            for reference in frame.source.references:
                point = reference.footpoint_px
                box = reference.bbox_xyxy
                writer.writerow(
                    {
                        "frame": frame.source.frame_index,
                        "timestamp_s": f"{frame.source.timestamp_s:.3f}",
                        "person_identity": reference.identity,
                        "visibility": "visible" if reference.visible else "NOT_OBSERVED",
                        "bbox_xyxy_px": "" if box is None else ",".join(str(value) for value in box),
                        "footpoint_x_px": "" if point is None else f"{point[0]:.3f}",
                        "footpoint_y_px": "" if point is None else f"{point[1]:.3f}",
                    }
                )


def write_tracking_csv(path: str | Path, metrics: list[TrackingScenarioMetrics], max_missing_frames: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "scenario",
        "method",
        "frame",
        "timestamp_s",
        "person_identity",
        "visibility",
        "expected_id",
        "observed_track_id",
        "predicted_track_id",
        "expected_footpoint_x_px",
        "expected_footpoint_y_px",
        "observed_footpoint_x_px",
        "observed_footpoint_y_px",
        "predicted_footpoint_x_px",
        "predicted_footpoint_y_px",
        "track_state",
        "association_type",
        "id_switch",
        "id_switch_reason",
        "expired_track_ids",
        "max_missing_frames",
        "visible_observation_coverage",
        "id_switches_total",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in metrics:
            for record in result.records:
                expected = record.expected_footpoint_px
                observed = record.observed_footpoint_px
                predicted = record.predicted_footpoint_px
                writer.writerow(
                    {
                        "scenario": record.scenario,
                        "method": record.method,
                        "frame": record.frame_index,
                        "timestamp_s": f"{record.timestamp_s:.3f}",
                        "person_identity": record.person_identity,
                        "visibility": "visible" if record.visible else "NOT_OBSERVED",
                        "expected_id": record.person_identity,
                        "observed_track_id": "" if record.observed_track_id is None else record.observed_track_id,
                        "predicted_track_id": "" if record.predicted_track_id is None else record.predicted_track_id,
                        "expected_footpoint_x_px": "" if expected is None else f"{expected[0]:.3f}",
                        "expected_footpoint_y_px": "" if expected is None else f"{expected[1]:.3f}",
                        "observed_footpoint_x_px": "" if observed is None else f"{observed[0]:.3f}",
                        "observed_footpoint_y_px": "" if observed is None else f"{observed[1]:.3f}",
                        "predicted_footpoint_x_px": "" if predicted is None else f"{predicted[0]:.3f}",
                        "predicted_footpoint_y_px": "" if predicted is None else f"{predicted[1]:.3f}",
                        "track_state": record.track_state,
                        "association_type": record.association_type,
                        "id_switch": str(record.id_switch).lower(),
                        "id_switch_reason": record.id_switch_reason,
                        "expired_track_ids": ";".join(str(value) for value in record.expired_track_ids),
                        "max_missing_frames": max_missing_frames,
                        "visible_observation_coverage": f"{result.coverage:.6f}",
                        "id_switches_total": result.id_switches,
                    }
                )
