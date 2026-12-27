from __future__ import annotations

import csv
from pathlib import Path

import cv2
import pytest

from minesafe.datasets.annotation_reader import (
    AnnotationAlignmentError,
    MANIFEST_PATH,
    PROJECT_ROOT,
    open_annotation_alignment_replay,
    read_annotation_rows,
    swap_annotation_rows,
)
from minesafe.datasets.synthetic_sequences import ANNOTATION_FIELDS, DEFAULT_CONFIG, load_sequence_config
from minesafe.visualization.annotation_alignment import render_visibility_diagnostic
from minesafe.intrusion.visibility_diagnostics import (
    _open_with_annotation_copy,
    find_visibility_transitions,
    run_headless,
    visibility_by_frame,
)


def test_development_transitions_are_keyed_to_frames_and_video_time() -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    replay = open_annotation_alignment_replay(development.sequence_id)
    try:
        states = visibility_by_frame(replay)
        transitions = find_visibility_transitions(states, config.fps)
    finally:
        replay.close()

    assert transitions["first_occlusion"] == {
        "frame_id": 20,
        "video_time_s": 1.0,
        "previous_frame_id": 19,
        "next_frame_id": 21,
        "visibility_before": "VISIBLE",
        "visibility_after": "NOT_OBSERVED",
    }
    assert transitions["first_recovery"] == {
        "frame_id": 25,
        "video_time_s": 1.25,
        "previous_frame_id": 24,
        "next_frame_id": 26,
        "visibility_before": "NOT_OBSERVED",
        "visibility_after": "VISIBLE",
    }


def test_reordering_rows_leaves_keyed_visibility_timeline_unchanged(tmp_path: Path) -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    annotation_path = PROJECT_ROOT / development.annotation_path
    clean_rows = read_annotation_rows(annotation_path)
    shuffled_rows = swap_annotation_rows(clean_rows, 12, 22)
    shuffled_path = tmp_path / "shuffled.csv"
    with shuffled_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(shuffled_rows)

    replay = _open_with_annotation_copy(
        development.sequence_id, DEFAULT_CONFIG, MANIFEST_PATH, shuffled_path, tmp_path
    )
    try:
        states = visibility_by_frame(replay)
        image, row = replay.read_frame(12)
        diagnostic = render_visibility_diagnostic(
            image, row, config.frames, config.fps, config.polygon_px, states, 12, view_width=320
        )
    finally:
        replay.close()

    clean_states = [row["visibility"] for row in clean_rows]
    assert states == clean_states
    assert diagnostic.shape == (285, 652, 3)
    assert row["frame_id"] == "12"
    assert row["visibility"] == "VISIBLE"


def test_deleted_row_is_rejected_by_the_same_manifest_video_reader(tmp_path: Path) -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    clean_rows = read_annotation_rows(PROJECT_ROOT / development.annotation_path)
    missing_path = tmp_path / "missing_frame22.csv"
    rows_without_22 = [row for row in clean_rows if int(row["frame_id"]) != 22]
    with missing_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows_without_22)

    with pytest.raises(
        AnnotationAlignmentError,
        match=r"missing annotation key \(sequence_id='haul-road-west-development-seed-041', frame_id=22\)",
    ):
        _open_with_annotation_copy(
            development.sequence_id, DEFAULT_CONFIG, MANIFEST_PATH, missing_path, tmp_path
        )


def test_headless_d02_export_reports_transitions_and_reference_only_change(tmp_path: Path) -> None:
    result = run_headless(output_dir=tmp_path)
    assert result["decoded_frames"] == 60
    assert result["transitions"]["first_occlusion"]["frame_id"] == 20
    assert result["transitions"]["first_recovery"]["frame_id"] == 25
    assert result["row_reorder_check"]["visibility_changes"] == 0
    assert result["row_reorder_check"]["passed"] is True
    assert "frame_id=22" in result["missing_row_check"]["error"]
    assert result["manual_reference_change"]["visibility_before"] == "VISIBLE"
    assert result["manual_reference_change"]["visibility_after"] == "NOT_OBSERVED"
    assert result["manual_reference_change"]["video_pixels_unchanged"] is True
    assert result["manual_reference_change"]["timeline_changed_frame_ids"] == [12]
    assert cv2.imread(result["evidence"]["transition_png"]) is not None
    assert cv2.imread(result["evidence"]["manual_change_png"]) is not None
