"""Validation for session-level perception dataset manifests."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import csv
from pathlib import Path
from typing import Any

import cv2
import yaml


class ManifestValidationError(ValueError):
    """Raised when a manifest contains missing files or split leakage."""


def validate_dataset_manifest(
    manifest_path: str | Path,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    manifest_file = Path(manifest_path)
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    try:
        with manifest_file.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise ManifestValidationError(f"Cannot read dataset manifest {manifest_file}: {error}") from error
    if not isinstance(document, dict) or not isinstance(document.get("clips"), list):
        raise ManifestValidationError("Manifest must contain a clips list")

    errors: list[str] = []
    ids: set[str] = set()
    sessions_by_partition: dict[str, set[str]] = {"development": set(), "evaluation": set()}
    sequence_splits: dict[str, set[str]] = {}
    scenario_splits: dict[str, set[str]] = {}
    available = 0
    annotation_rows: dict[str, int] = {}

    for index, clip in enumerate(document["clips"]):
        where = f"clips[{index}]"
        if not isinstance(clip, dict):
            errors.append(f"{where} must be a mapping")
            continue
        clip_id = str(clip.get("clip_id", "")).strip()
        if not clip_id:
            errors.append(f"{where} is missing clip_id")
        elif clip_id in ids:
            errors.append(f"duplicate clip_id: {clip_id}")
        ids.add(clip_id)

        partition = clip.get("partition")
        session_id = str(clip.get("session_id") or "").strip()
        if partition in sessions_by_partition and session_id:
            sessions_by_partition[partition].add(session_id)
        if partition in sessions_by_partition:
            for field, collection in (("sequence_id", sequence_splits), ("scenario_id", scenario_splits)):
                identifier = str(clip.get(field) or "").strip()
                if identifier:
                    collection.setdefault(identifier, set()).add(str(partition))

        if not isinstance(clip.get("available"), bool):
            errors.append(f"{clip_id or where} must declare available as true or false")
            continue
        if not clip["available"]:
            continue

        available += 1
        if partition not in sessions_by_partition:
            errors.append(f"available clip {clip_id} must use development or evaluation partition")
        elif not session_id:
            errors.append(f"available clip {clip_id} is missing session_id")

        try:
            fps = float(clip.get("fps"))
            time_base = float(clip.get("time_base_s"))
            if fps <= 0 or time_base < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"available clip {clip_id} needs positive fps and non-negative time_base_s")

        for key in ("source_config_path", "generator_path", "annotation_path"):
            value = clip.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"available clip {clip_id} is missing {key}")
                continue
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = root / candidate
            if not candidate.is_file():
                errors.append(f"available clip {clip_id} references missing {key}: {value}")
                continue
            if key == "annotation_path":
                try:
                    with candidate.open("r", encoding="utf-8", newline="") as handle:
                        reader = csv.DictReader(handle)
                        if not reader.fieldnames:
                            raise ValueError("CSV header is missing")
                        row_count = sum(1 for _ in reader)
                    if row_count == 0:
                        raise ValueError("CSV contains no annotation rows")
                    annotation_rows[clip_id] = row_count
                except (OSError, UnicodeError, csv.Error, ValueError) as error:
                    errors.append(f"available clip {clip_id} has unreadable annotations at {value}: {error}")

        # Video paths are optional for the older Tracking/Event manifest entries, but
        # any manifest entry that declares one promises a readable local clip.
        video_value = clip.get("video_path")
        if video_value is not None:
            if not isinstance(video_value, str) or not video_value.strip():
                errors.append(f"available clip {clip_id} has invalid video_path")
            else:
                video_path = Path(video_value)
                if not video_path.is_absolute():
                    video_path = root / video_path
                if not video_path.is_file():
                    errors.append(f"available clip {clip_id} references missing video_path: {video_value}")
                else:
                    capture = cv2.VideoCapture(str(video_path))
                    if not capture.isOpened():
                        errors.append(f"available clip {clip_id} has unreadable video at {video_value}")
                    else:
                        declared_frames = clip.get("frame_count")
                        actual_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                        actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        capture.release()
                        if declared_frames is not None:
                            try:
                                expected_frames = int(declared_frames)
                            except (TypeError, ValueError):
                                errors.append(f"available clip {clip_id} has invalid frame_count: {declared_frames!r}")
                            else:
                                if actual_frames != expected_frames:
                                    errors.append(
                                        f"available clip {clip_id} video frame_count is {actual_frames}, "
                                        f"expected {expected_frames}"
                                    )
                        for dimension, actual in (("width", actual_width), ("height", actual_height)):
                            expected = clip.get(dimension)
                            if expected is not None:
                                try:
                                    expected_dimension = int(expected)
                                except (TypeError, ValueError):
                                    errors.append(f"available clip {clip_id} has invalid {dimension}: {expected!r}")
                                else:
                                    if actual != expected_dimension:
                                        errors.append(
                                            f"available clip {clip_id} video {dimension} is {actual}, "
                                            f"expected {expected_dimension}"
                                        )

    shared = sorted(sessions_by_partition["development"] & sessions_by_partition["evaluation"])
    if shared:
        errors.append("session_id shared by development and evaluation: " + ", ".join(shared))
    for label, split_map in (("sequence_id", sequence_splits), ("scenario_id", scenario_splits)):
        shared_ids = sorted(identifier for identifier, splits in split_map.items() if len(splits) > 1)
        if shared_ids:
            errors.append(f"{label} shared by development and evaluation: " + ", ".join(shared_ids))
    for partition in ("development", "evaluation"):
        if not sessions_by_partition[partition]:
            errors.append(f"manifest has no available {partition} session")
    if available < 2:
        errors.append("manifest needs at least two available clips for development and evaluation")
    if errors:
        raise ManifestValidationError("Dataset manifest invalid:\n- " + "\n- ".join(errors))

    return {
        "valid": True,
        "manifest_path": str(manifest_file),
        "available_clips": available,
        "available_clip_ids": sorted(ids.intersection(
            str(clip.get("clip_id", "")) for clip in document["clips"]
            if isinstance(clip, dict) and clip.get("available") is True
        )),
        "development_sessions": sorted(sessions_by_partition["development"]),
        "evaluation_sessions": sorted(sessions_by_partition["evaluation"]),
        "shared_session_ids": shared,
        "annotation_rows": annotation_rows,
        "unavailable_clip_ids": sorted(
            str(clip.get("clip_id", "")) for clip in document["clips"]
            if isinstance(clip, dict) and clip.get("available") is False
        ),
    }
