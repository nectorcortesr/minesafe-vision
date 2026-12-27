from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from minesafe.datasets.annotation_reader import (
    AnnotationAlignmentError,
    compare_alignment_methods,
    index_annotation_rows,
    open_annotation_alignment_replay,
    read_annotation_rows,
    swap_annotation_rows,
)
from minesafe.datasets.synthetic_sequences import (
    ANNOTATION_FIELDS,
    DEFAULT_CONFIG,
    generate_sequence_assets,
    load_sequence_config,
    render_m1_frame,
)
from minesafe.visualization.annotation_alignment import render_m1_overlay


ROOT = Path(__file__).parents[2]


def _rows_from_simulator(config, sequence) -> list[dict[str, str]]:
    rows = []
    for frame_id in range(config.frames):
        _, row = render_m1_frame(frame_id, config, sequence)
        rows.append({key: "" if value is None else str(value) for key, value in row.items()})
    return rows


def test_seeded_sequences_have_required_development_visibility_and_separate_scenarios() -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    evaluation = next(item for item in config.sequences if item.partition == "evaluation")
    assert (config.width, config.height, config.fps, config.frames) == (640, 360, 20, 60)
    assert (development.seed, evaluation.seed) == (41, 73)
    assert development.sequence_id != evaluation.sequence_id
    assert development.scenario_id != evaluation.scenario_id
    assert development.start_x_px + development.step_x_px * 12 == 204

    _, frame_12 = render_m1_frame(12, config, development)
    _, frame_22 = render_m1_frame(22, config, development)
    assert frame_12["visibility"] == "VISIBLE"
    assert frame_12["timestamp_s"] == "0.600"
    assert frame_22["visibility"] == "NOT_OBSERVED"
    assert frame_22["timestamp_s"] == "1.100"
    assert all(frame_22[field] == "" for field in ANNOTATION_FIELDS[-4:])


def test_clean_and_swapped_rows_compare_by_index_and_composite_key() -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    clean_rows = _rows_from_simulator(config, development)

    clean = compare_alignment_methods(
        clean_rows, clean_rows, development.sequence_id, config.frames, config.fps
    )
    swapped_rows = swap_annotation_rows(clean_rows, 12, 22)
    swapped = compare_alignment_methods(
        clean_rows, swapped_rows, development.sequence_id, config.frames, config.fps
    )

    assert (clean["position_misaligned_frames"], clean["key_misaligned_frames"]) == (0, 0)
    assert (swapped["position_misaligned_frames"], swapped["key_misaligned_frames"]) == (2, 0)
    assert [row["frame_id"] for row in swapped["per_frame"] if row["position_misaligned"]] == [12, 22]
    assert swapped["per_frame"][12]["position_visibility"] == "NOT_OBSERVED"
    assert swapped["per_frame"][12]["key_visibility"] == "VISIBLE"
    assert swapped["per_frame"][22]["position_visibility"] == "VISIBLE"
    assert swapped["per_frame"][22]["key_visibility"] == "NOT_OBSERVED"


def test_duplicate_annotation_key_is_rejected_with_sequence_and_frame() -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    rows = _rows_from_simulator(config, development)
    rows.append(dict(rows[22]))

    with pytest.raises(
        AnnotationAlignmentError,
        match=r"duplicate annotation key \(sequence_id='haul-road-west-development-seed-041', frame_id=22\)",
    ):
        index_annotation_rows(rows, development.sequence_id, config.frames, config.fps)


def test_missing_annotation_key_is_rejected_before_display() -> None:
    config = load_sequence_config()
    development = next(item for item in config.sequences if item.partition == "development")
    rows = _rows_from_simulator(config, development)
    rows.pop(12)

    with pytest.raises(AnnotationAlignmentError, match="frame_id=12"):
        index_annotation_rows(rows, development.sequence_id, config.frames, config.fps)


def test_opencv_clip_reader_joins_shuffled_labels_by_frame_key(tmp_path: Path) -> None:
    document = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw_sequence = next(item for item in document["sequences"] if item["partition"] == "development")
    raw_sequence["video_path"] = str(tmp_path / "development.mp4")
    raw_sequence["annotation_path"] = str(tmp_path / "development.csv")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    config = load_sequence_config(config_path)
    sequence = config.sequences[0]
    generate_sequence_assets(config, sequence, tmp_path)

    rows = read_annotation_rows(sequence.annotation_path)
    shuffled = swap_annotation_rows(rows, 12, 22)
    shuffled_path = tmp_path / "shuffled.csv"
    with shuffled_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(shuffled)
    raw_sequence["annotation_path"] = str(shuffled_path)
    config_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    manifest = {
        "clips": [
            {
                "clip_id": sequence.clip_id,
                "sequence_id": sequence.sequence_id,
                "scenario_id": sequence.scenario_id,
                "partition": sequence.partition,
                "video_path": sequence.video_path,
                "annotation_path": str(shuffled_path),
            }
        ]
    }
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    replay = open_annotation_alignment_replay(
        sequence.sequence_id, config_path, manifest_path, project_root=tmp_path
    )
    try:
        frame_12, annotation_12 = replay.read_frame(12)
        frame_22, annotation_22 = replay.read_frame(22)
        assert frame_12.shape[:2] == (360, 640)
        assert frame_22.shape[:2] == (360, 640)
        assert annotation_12["frame_id"] == "12"
        assert annotation_12["visibility"] == "VISIBLE"
        assert annotation_22["frame_id"] == "22"
        assert annotation_22["visibility"] == "NOT_OBSERVED"
        overlay = render_m1_overlay(frame_22, annotation_22, 60, 20, config.polygon_px)
        assert overlay.shape == frame_22.shape
    finally:
        replay.close()

