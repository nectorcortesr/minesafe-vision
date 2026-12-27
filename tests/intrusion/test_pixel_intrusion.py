from __future__ import annotations

import csv
from pathlib import Path

import cv2

from minesafe.intrusion.pixel_baseline import (
    classify_support_point,
    derive_events,
    group_unknown_segments,
    load_pixel_intrusion_config,
    run_headless,
    score_events,
    support_point_from_annotation,
)


def test_polygon_boundary_is_inside_by_default_and_can_be_switched_to_outside() -> None:
    config = load_pixel_intrusion_config()
    left_edge = (200.0, 280.0)
    interior = (260.0, 280.0)

    assert classify_support_point(left_edge, config.polygon_px, include_boundary=True) == "INSIDE"
    assert classify_support_point(left_edge, config.polygon_px, include_boundary=False) == "OUTSIDE"
    assert classify_support_point(interior, config.polygon_px, include_boundary=False) == "INSIDE"


def test_missing_or_invalid_annotation_cannot_create_a_support_point() -> None:
    assert support_point_from_annotation({"visibility": "NOT_OBSERVED"}) is None
    assert support_point_from_annotation(
        {
            "visibility": "VISIBLE",
            "support_visible": "false",
            "bbox_x1_px": "10",
            "bbox_y1_px": "20",
            "bbox_x2_px": "30",
            "bbox_y2_px": "40",
        }
    ) is None
    assert support_point_from_annotation(
        {"visibility": "VISIBLE", "bbox_x1_px": "20", "bbox_y1_px": "30", "bbox_x2_px": "10", "bbox_y2_px": "40"}
    ) is None
    assert support_point_from_annotation(
        {"visibility": "VISIBLE", "bbox_x1_px": "nan", "bbox_y1_px": "30", "bbox_x2_px": "40", "bbox_y2_px": "50"}
    ) is None


def test_outside_unknown_inside_does_not_confirm_a_b_entry() -> None:
    records = [
        {"sequence_id": "seq", "frame_id": 0, "video_time_s": 0.0, "state_a": "OUTSIDE", "state_b": "OUTSIDE"},
        {"sequence_id": "seq", "frame_id": 1, "video_time_s": 0.05, "state_a": "OUTSIDE", "state_b": "UNKNOWN"},
        {"sequence_id": "seq", "frame_id": 2, "video_time_s": 0.10, "state_a": "OUTSIDE", "state_b": "UNKNOWN"},
        {"sequence_id": "seq", "frame_id": 3, "video_time_s": 0.15, "state_a": "INSIDE", "state_b": "INSIDE"},
    ]

    assert derive_events(records, "state_b") == []
    assert derive_events(records, "state_a") == [
        {"kind": "ENTRY", "frame_id": 3, "video_time_s": 0.15}
    ]
    assert group_unknown_segments(records, 20) == [
        {"sequence_id": "seq", "first_frame_id": 1, "last_frame_id": 2, "frame_count": 2, "duration_s": 0.1}
    ]


def test_missing_frame_id_breaks_transition_and_unknown_segment() -> None:
    records = [
        {"sequence_id": "seq", "frame_id": 0, "video_time_s": 0.0, "state_a": "OUTSIDE", "state_b": "OUTSIDE"},
        {"sequence_id": "seq", "frame_id": 2, "video_time_s": 0.1, "state_a": "INSIDE", "state_b": "UNKNOWN"},
        {"sequence_id": "seq", "frame_id": 4, "video_time_s": 0.2, "state_a": "OUTSIDE", "state_b": "UNKNOWN"},
    ]

    assert derive_events(records, "state_a") == []
    assert group_unknown_segments(records, 20) == [
        {"sequence_id": "seq", "first_frame_id": 2, "last_frame_id": 2, "frame_count": 1, "duration_s": 0.05},
        {"sequence_id": "seq", "first_frame_id": 4, "last_frame_id": 4, "frame_count": 1, "duration_s": 0.05},
    ]


def test_event_matching_uses_event_kind_and_exact_frame() -> None:
    predicted = [{"kind": "ENTRY", "frame_id": 1}, {"kind": "EXIT", "frame_id": 2}]
    reference = [{"kind": "ENTRY", "frame_id": 1}, {"kind": "EXIT", "frame_id": 5}]

    score = score_events(predicted, reference)
    assert (score["tp"], score["fp"], score["fn"]) == (1, 1, 1)


def test_headless_replay_exports_expected_ab_comparison_and_reserved_partition(tmp_path: Path) -> None:
    summary = run_headless(output_dir=tmp_path)
    controlled = summary["controlled_development"]
    mode_a = controlled["A_unknown_as_outside"]
    mode_b = controlled["B_unknown_preserved"]

    assert [event["frame_id"] for event in mode_a["events"] if event["kind"] == "ENTRY"] == [1, 4]
    assert [event["frame_id"] for event in mode_a["events"] if event["kind"] == "EXIT"] == [2, 5]
    assert [event["frame_id"] for event in mode_b["events"] if event["kind"] == "ENTRY"] == [1]
    assert [event["frame_id"] for event in mode_b["events"] if event["kind"] == "EXIT"] == [5]
    assert (mode_a["score"]["tp"], mode_a["score"]["fp"], mode_a["score"]["fn"]) == (2, 2, 0)
    assert (mode_b["score"]["tp"], mode_b["score"]["fp"], mode_b["score"]["fn"]) == (2, 0, 0)
    assert mode_b["unknown_segments"] == [
        {"sequence_id": "controlled-support-occlusion-seed-303", "first_frame_id": 2, "last_frame_id": 3, "frame_count": 2, "duration_s": 0.1}
    ]
    assert summary["manifest_partition_runs"]["configuration_frozen_after_development"] is True
    assert [result["partition"] for result in summary["manifest_partition_runs"]["results"]] == [
        "development",
        "evaluation",
    ]
    assert [event["frame_id"] for event in summary["manifest_partition_runs"]["results"][1]["B_unknown_preserved"]["events"]] == [12, 34]

    csv_path = Path(summary["evidence"]["frame_results_csv"])
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    controlled_rows = [row for row in rows if row["sequence_id"] == "controlled-support-occlusion-seed-303"]
    assert len(controlled_rows) == 6
    assert controlled_rows[2]["state_b"] == "UNKNOWN"
    assert controlled_rows[4]["state_b"] == "INSIDE"
    assert cv2.imread(summary["evidence"]["comparison_png"]) is not None
    assert cv2.VideoCapture(summary["evidence"]["annotated_video"]).isOpened()

