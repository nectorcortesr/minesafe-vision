"""Frame-keyed video/annotation access and annotation alignment alignment experiments."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import yaml

from minesafe.datasets.synthetic_sequences import (
    DEFAULT_CONFIG,
    SyntheticSequenceConfig,
    SyntheticSequenceSpec,
    load_sequence_config,
)


MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "sequence_manifest.yaml"
BOX_FIELDS = ("bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px")


class AnnotationAlignmentError(ValueError):
    """A sequence annotation table cannot be safely joined to video frames."""


@dataclass
class AnnotatedSequenceReplay:
    config: SyntheticSequenceConfig
    sequence: SyntheticSequenceSpec
    video_path: Path
    annotation_path: Path
    annotations_by_key: dict[tuple[str, int], dict[str, str]]
    capture: cv2.VideoCapture

    def read_frame(self, frame_id: int) -> tuple[Any, dict[str, str]]:
        key = (self.sequence.sequence_id, frame_id)
        if key not in self.annotations_by_key:
            raise AnnotationAlignmentError(
                f"missing annotation key (sequence_id={key[0]!r}, frame_id={key[1]})"
            )
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, image = self.capture.read()
        if not ok:
            raise RuntimeError(f"Could not decode video frame {frame_id} from {self.video_path}")
        row = self.annotations_by_key[key]
        if int(row["frame_id"]) != frame_id:
            raise AnnotationAlignmentError(
                f"video frame {frame_id} joined to unexpected annotation key "
                f"(sequence_id={row['sequence_id']!r}, frame_id={row['frame_id']})"
            )
        return image, row

    def close(self) -> None:
        self.capture.release()


def read_annotation_rows(path: str | Path) -> list[dict[str, str]]:
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"sequence_id", "frame_id", "timestamp_s", "visibility", *BOX_FIELDS}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise AnnotationAlignmentError(
                    f"annotation table {path} is missing fields: {', '.join(sorted(missing))}"
                )
            return [dict(row) for row in reader]
    except OSError as error:
        raise AnnotationAlignmentError(f"cannot read annotation table {path}: {error}") from error


def index_annotation_rows(
    rows: Iterable[dict[str, Any]],
    sequence_id: str,
    frame_count: int,
    fps: int,
) -> dict[tuple[str, int], dict[str, str]]:
    """Validate identities and build a complete index before any overlay is drawn."""
    indexed: dict[tuple[str, int], dict[str, str]] = {}
    for row_number, raw in enumerate(rows, start=2):
        try:
            row_sequence = str(raw["sequence_id"])
            frame_id = int(raw["frame_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise AnnotationAlignmentError(f"invalid annotation key on CSV row {row_number}") from error
        key = (row_sequence, frame_id)
        if row_sequence != sequence_id:
            raise AnnotationAlignmentError(
                f"unexpected annotation key (sequence_id={row_sequence!r}, frame_id={frame_id}); "
                f"expected sequence_id={sequence_id!r}"
            )
        if frame_id < 0 or frame_id >= frame_count:
            raise AnnotationAlignmentError(
                f"annotation key out of range (sequence_id={row_sequence!r}, frame_id={frame_id})"
            )
        if key in indexed:
            raise AnnotationAlignmentError(
                f"duplicate annotation key (sequence_id={row_sequence!r}, frame_id={frame_id})"
            )
        row = {str(name): "" if value is None else str(value) for name, value in raw.items()}
        visibility = row.get("visibility", "")
        if visibility not in {"VISIBLE", "NOT_OBSERVED"}:
            raise AnnotationAlignmentError(
                f"invalid visibility for key (sequence_id={row_sequence!r}, frame_id={frame_id}): {visibility!r}"
            )
        box_values = [row.get(field, "").strip() for field in BOX_FIELDS]
        if visibility == "VISIBLE":
            if any(value == "" for value in box_values):
                raise AnnotationAlignmentError(
                    f"visible annotation has no xyxy box at key (sequence_id={row_sequence!r}, frame_id={frame_id})"
                )
            try:
                box = [int(value) for value in box_values]
            except ValueError as error:
                raise AnnotationAlignmentError(
                    f"invalid xyxy box at key (sequence_id={row_sequence!r}, frame_id={frame_id})"
                ) from error
            if box[2] < box[0] or box[3] < box[1]:
                raise AnnotationAlignmentError(
                    f"invalid xyxy ordering at key (sequence_id={row_sequence!r}, frame_id={frame_id})"
                )
        elif any(value != "" for value in box_values):
            raise AnnotationAlignmentError(
                f"NOT_OBSERVED annotation must not carry a box at key "
                f"(sequence_id={row_sequence!r}, frame_id={frame_id})"
            )
        try:
            timestamp = float(row["timestamp_s"])
        except (KeyError, ValueError) as error:
            raise AnnotationAlignmentError(
                f"invalid timestamp at key (sequence_id={row_sequence!r}, frame_id={frame_id})"
            ) from error
        expected_time = frame_id / fps
        if abs(timestamp - expected_time) > 1e-6:
            raise AnnotationAlignmentError(
                f"timestamp mismatch at key (sequence_id={row_sequence!r}, frame_id={frame_id}): "
                f"{timestamp:.6f}s != {expected_time:.6f}s"
            )
        indexed[key] = row

    for frame_id in range(frame_count):
        key = (sequence_id, frame_id)
        if key not in indexed:
            raise AnnotationAlignmentError(
                f"missing annotation key (sequence_id={sequence_id!r}, frame_id={frame_id})"
            )
    return indexed


def open_annotation_alignment_replay(
    sequence_id: str,
    config_path: str | Path = DEFAULT_CONFIG,
    manifest_path: str | Path = MANIFEST_PATH,
    project_root: str | Path = PROJECT_ROOT,
) -> AnnotatedSequenceReplay:
    """Resolve a sequence through config/manifest and validate before display."""
    root = Path(project_root)
    config = load_sequence_config(config_path)
    sequence = next((item for item in config.sequences if item.sequence_id == sequence_id), None)
    if sequence is None:
        raise KeyError(f"unknown annotation alignment sequence_id: {sequence_id}")

    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    manifest_clip = next(
        (item for item in document.get("clips", []) if item.get("sequence_id") == sequence_id),
        None,
    )
    if manifest_clip is None:
        raise AnnotationAlignmentError(f"sequence_id={sequence_id!r} is missing from {manifest_path}")
    for field in ("clip_id", "scenario_id", "partition", "video_path", "annotation_path"):
        if str(manifest_clip.get(field)) != str(getattr(sequence, field)):
            raise AnnotationAlignmentError(
                f"manifest/config mismatch for sequence_id={sequence_id!r}, field={field}: "
                f"{manifest_clip.get(field)!r} != {getattr(sequence, field)!r}"
            )

    video_path = Path(sequence.video_path)
    annotation_path = Path(sequence.annotation_path)
    if not video_path.is_absolute():
        video_path = root / video_path
    if not annotation_path.is_absolute():
        annotation_path = root / annotation_path
    rows = read_annotation_rows(annotation_path)
    indexed = index_annotation_rows(rows, sequence_id, config.frames, config.fps)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"could not open video for sequence_id={sequence_id!r}: {video_path}")
    actual_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if actual_frames != config.frames or (actual_width, actual_height) != (config.width, config.height):
        capture.release()
        raise RuntimeError(
            f"video metadata mismatch for sequence_id={sequence_id!r}: "
            f"{actual_frames} frames at {actual_width}x{actual_height}, expected "
            f"{config.frames} at {config.width}x{config.height}"
        )
    return AnnotatedSequenceReplay(config, sequence, video_path, annotation_path, indexed, capture)


def swap_annotation_rows(
    rows: list[dict[str, str]], first_frame_id: int, second_frame_id: int
) -> list[dict[str, str]]:
    """Return an experiment-only copy with two complete rows exchanged."""
    result = [dict(row) for row in rows]
    first_index = next((i for i, row in enumerate(result) if int(row["frame_id"]) == first_frame_id), None)
    second_index = next((i for i, row in enumerate(result) if int(row["frame_id"]) == second_frame_id), None)
    if first_index is None or second_index is None:
        raise AnnotationAlignmentError(
            f"cannot swap missing frame keys {first_frame_id} and {second_frame_id}"
        )
    result[first_index], result[second_index] = result[second_index], result[first_index]
    return result


def annotation_signature(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row.get(field, "")) for field in ("visibility", *BOX_FIELDS))


def compare_alignment_methods(
    clean_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    sequence_id: str,
    frame_count: int,
    fps: int,
) -> dict[str, Any]:
    """Score position-based and composite-key joins against the clean fixture."""
    truth_by_key = index_annotation_rows(clean_rows, sequence_id, frame_count, fps)
    keyed = index_annotation_rows(candidate_rows, sequence_id, frame_count, fps)
    if len(candidate_rows) != frame_count:
        raise AnnotationAlignmentError(
            f"position join needs {frame_count} annotation rows, found {len(candidate_rows)}"
        )
    by_position: list[dict[str, str]] = candidate_rows
    per_frame: list[dict[str, Any]] = []
    for frame_id in range(frame_count):
        truth = truth_by_key[(sequence_id, frame_id)]
        position_row = by_position[frame_id]
        key_row = keyed[(sequence_id, frame_id)]
        position_key_mismatch = int(position_row["frame_id"]) != frame_id
        key_key_mismatch = int(key_row["frame_id"]) != frame_id
        position_content_mismatch = annotation_signature(position_row) != annotation_signature(truth)
        key_content_mismatch = annotation_signature(key_row) != annotation_signature(truth)
        position_wrong = position_key_mismatch or position_content_mismatch
        key_wrong = key_key_mismatch or key_content_mismatch
        per_frame.append(
            {
                "frame_id": frame_id,
                "timestamp_s": f"{frame_id / fps:.3f}",
                "expected_annotation_frame_id": frame_id,
                "position_annotation_frame_id": int(position_row["frame_id"]),
                "key_annotation_frame_id": int(key_row["frame_id"]),
                "position_visibility": position_row["visibility"],
                "key_visibility": key_row["visibility"],
                "position_key_mismatch": position_key_mismatch,
                "key_key_mismatch": key_key_mismatch,
                "position_content_mismatch": position_content_mismatch,
                "key_content_mismatch": key_content_mismatch,
                "position_misaligned": position_wrong,
                "key_misaligned": key_wrong,
            }
        )
    return {
        "position_misaligned_frames": sum(item["position_misaligned"] for item in per_frame),
        "key_misaligned_frames": sum(item["key_misaligned"] for item in per_frame),
        "decoded_frames": frame_count,
        "per_frame": per_frame,
    }
