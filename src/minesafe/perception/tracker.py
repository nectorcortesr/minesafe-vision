"""Frame-to-frame association trackers with separate motion models."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from math import hypot
from typing import Literal

from minesafe.perception.synthetic_detections import Box
from minesafe.perception.synthetic_tracks import Point


TrackingMethod = Literal["last_position", "constant_velocity"]


@dataclass(frozen=True)
class Detection:
    """An image-only detection; no simulator identity is carried into a tracker."""

    bbox_xyxy: Box
    footpoint_px: Point


@dataclass(frozen=True)
class TrackObservation:
    detection_index: int
    track_id: int
    bbox_xyxy: Box
    footpoint_px: Point
    association_type: str


@dataclass(frozen=True)
class PredictedTrack:
    track_id: int
    footpoint_px: Point
    bbox_xyxy: Box
    missing_frames: int


@dataclass(frozen=True)
class TrackingFrame:
    frame_index: int
    timestamp_s: float
    observations: tuple[TrackObservation, ...]
    predictions: tuple[PredictedTrack, ...]
    expired_track_ids: tuple[int, ...]
    active_track_ids: tuple[int, ...]


@dataclass(frozen=True)
class TrackerConfig:
    method: TrackingMethod
    max_missing_frames: int = 3
    max_distance_px_per_frame: float = 20.0
    bbox_width_px: int = 20
    bbox_height_px: int = 40


@dataclass(frozen=True)
class _PointObservation:
    frame_index: int
    timestamp_s: float
    footpoint_px: Point
    bbox_xyxy: Box


@dataclass
class _TrackState:
    track_id: int
    history: list[_PointObservation] = field(default_factory=list)
    missing_frames: int = 0
    active: bool = True


def optimal_one_to_one_assignment(
    track_ids: list[int],
    detection_points: list[Point],
    target_points: dict[int, Point],
    maximum_distances: dict[int, float],
) -> tuple[tuple[int, int, float], ...]:
    """Maximize assignment count, then minimize total Euclidean distance.

    Ties are resolved by ascending track ID and then detection coordinates, not
    the detector's input order. The returned detection index refers to the
    original input list.
    """
    ordered_detections = sorted(
        range(len(detection_points)),
        key=lambda index: (detection_points[index][0], detection_points[index][1], index),
    )
    tracks = sorted(track_ids)
    best_key: tuple[object, ...] | None = None
    best_pairs: tuple[tuple[int, int, float], ...] = ()

    def search(
        track_offset: int,
        used: set[int],
        pairs: list[tuple[int, int, float]],
        total_distance: float,
    ) -> None:
        nonlocal best_key, best_pairs
        if track_offset == len(tracks):
            signature = tuple(
                (
                    track_id,
                    detection_points[detection_index][0],
                    detection_points[detection_index][1],
                )
                for track_id, detection_index, _ in sorted(pairs)
            )
            key: tuple[object, ...] = (-len(pairs), total_distance, signature)
            if best_key is None or key < best_key:
                best_key = key
                best_pairs = tuple(sorted(pairs))
            return

        track_id = tracks[track_offset]
        search(track_offset + 1, used, pairs, total_distance)
        target = target_points[track_id]
        gate = maximum_distances[track_id]
        for detection_index in ordered_detections:
            if detection_index in used:
                continue
            point = detection_points[detection_index]
            distance = hypot(point[0] - target[0], point[1] - target[1])
            if distance <= gate:
                used.add(detection_index)
                pairs.append((track_id, detection_index, distance))
                search(track_offset + 1, used, pairs, total_distance + distance)
                pairs.pop()
                used.remove(detection_index)

    search(0, set(), [], 0.0)
    return best_pairs


class TemporalAssociator:
    """Associate detections to IDs using last position or constant velocity."""

    def __init__(self, config: TrackerConfig) -> None:
        if config.max_missing_frames < 0:
            raise ValueError("max_missing_frames must be non-negative")
        if config.max_distance_px_per_frame <= 0:
            raise ValueError("max_distance_px_per_frame must be positive")
        self.config = config
        self._next_id = count(1)
        self._tracks: list[_TrackState] = []

    def reset(self) -> None:
        self._next_id = count(1)
        self._tracks = []

    def _target_position(self, track: _TrackState, timestamp_s: float) -> Point:
        last = track.history[-1]
        if self.config.method == "last_position" or len(track.history) < 2:
            return last.footpoint_px
        previous = track.history[-2]
        delta_t = last.timestamp_s - previous.timestamp_s
        if delta_t <= 0:
            return last.footpoint_px
        vx = (last.footpoint_px[0] - previous.footpoint_px[0]) / delta_t
        vy = (last.footpoint_px[1] - previous.footpoint_px[1]) / delta_t
        elapsed_s = timestamp_s - last.timestamp_s
        return last.footpoint_px[0] + vx * elapsed_s, last.footpoint_px[1] + vy * elapsed_s

    def _box_at(self, point: Point) -> Box:
        half_width = self.config.bbox_width_px / 2.0
        return (
            int(round(point[0] - half_width)),
            int(round(point[1] - self.config.bbox_height_px)),
            int(round(point[0] + half_width)),
            int(round(point[1])),
        )

    def update(
        self,
        frame_index: int,
        timestamp_s: float,
        detections: list[Detection] | tuple[Detection, ...],
    ) -> TrackingFrame:
        """Update from detections only; reference annotations are not accepted."""
        active_tracks = [track for track in self._tracks if track.active]
        targets = {
            track.track_id: self._target_position(track, timestamp_s)
            for track in active_tracks
            if track.history
        }
        gate_distances = {
            track.track_id: self.config.max_distance_px_per_frame
            * max(1, frame_index - track.history[-1].frame_index)
            for track in active_tracks
            if track.history
        }
        assignments = optimal_one_to_one_assignment(
            list(targets),
            [detection.footpoint_px for detection in detections],
            targets,
            gate_distances,
        )
        track_by_id = {track.track_id: track for track in active_tracks}
        track_by_detection = {detection_index: track_by_id[track_id] for track_id, detection_index, _ in assignments}
        observations: list[TrackObservation] = []
        matched_track_ids = {track_id for track_id, _, _ in assignments}

        for detection_index, detection in enumerate(detections):
            track = track_by_detection.get(detection_index)
            if track is None:
                track = _TrackState(track_id=next(self._next_id))
                self._tracks.append(track)
                association_type = "new_track"
            else:
                association_type = "reassociated" if track.missing_frames else "continued"
                track.missing_frames = 0
            track.history.append(
                _PointObservation(
                    frame_index=frame_index,
                    timestamp_s=timestamp_s,
                    footpoint_px=detection.footpoint_px,
                    bbox_xyxy=detection.bbox_xyxy,
                )
            )
            track.history = track.history[-2:]
            observations.append(
                TrackObservation(
                    detection_index=detection_index,
                    track_id=track.track_id,
                    bbox_xyxy=detection.bbox_xyxy,
                    footpoint_px=detection.footpoint_px,
                    association_type=association_type,
                )
            )

        predictions: list[PredictedTrack] = []
        expired: list[int] = []
        for track in active_tracks:
            if track.track_id in matched_track_ids:
                continue
            if not track.history:
                continue
            track.missing_frames += 1
            predicted_point = self._target_position(track, timestamp_s)
            predictions.append(
                PredictedTrack(
                    track_id=track.track_id,
                    footpoint_px=predicted_point,
                    bbox_xyxy=self._box_at(predicted_point),
                    missing_frames=track.missing_frames,
                )
            )
            if track.missing_frames > self.config.max_missing_frames:
                track.active = False
                expired.append(track.track_id)

        self._tracks = [track for track in self._tracks if track.active]
        return TrackingFrame(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            observations=tuple(sorted(observations, key=lambda item: item.detection_index)),
            predictions=tuple(sorted(predictions, key=lambda item: item.track_id)),
            expired_track_ids=tuple(sorted(expired)),
            active_track_ids=tuple(sorted(track.track_id for track in self._tracks if track.active)),
        )
