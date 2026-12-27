"""annotation alignment: reproducible OpenCV replay and clip/annotation alignment check."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from minesafe.datasets.manifest import validate_dataset_manifest
from minesafe.datasets.annotation_reader import (
    AnnotationAlignmentError,
    PROJECT_ROOT,
    compare_alignment_methods,
    index_annotation_rows,
    open_annotation_alignment_replay,
    read_annotation_rows,
    swap_annotation_rows,
)
from minesafe.datasets.synthetic_sequences import (
    ANNOTATION_FIELDS,
    DEFAULT_CONFIG,
    SyntheticSequenceConfig,
    SyntheticSequenceSpec,
    generate_sequence_assets,
    load_sequence_config,
)
from minesafe.visualization.annotation_alignment import render_m1_overlay


MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "sequence_manifest.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "intrusion" / "annotation_alignment"


def generate_dataset_assets(config_path: str | Path = DEFAULT_CONFIG) -> tuple[SyntheticSequenceConfig, list[dict[str, Any]]]:
    config = load_sequence_config(config_path)
    generated = [generate_sequence_assets(config, sequence) for sequence in config.sequences]
    return config, generated


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_alignment_csv(path: Path, comparison: dict[str, Any]) -> None:
    fields = (
        "frame_id", "timestamp_s", "expected_annotation_frame_id",
        "position_annotation_frame_id", "key_annotation_frame_id",
        "position_visibility", "key_visibility", "position_key_mismatch", "key_key_mismatch",
        "position_content_mismatch", "key_content_mismatch", "position_misaligned", "key_misaligned",
    )
    _write_csv(path, fields, comparison["per_frame"])


def _render_alignment_panel(
    raw_frame: np.ndarray,
    row: dict[str, str],
    frame_id: int,
    join_name: str,
    expected_annotation_frame_id: int,
    config: SyntheticSequenceConfig,
) -> np.ndarray:
    overlay = render_m1_overlay(
        raw_frame, row, config.frames, config.fps, config.polygon_px, video_frame_id=frame_id
    )
    header = np.full((34, overlay.shape[1], 3), (23, 30, 32), dtype=np.uint8)
    title = (
        f"VIDEO {frame_id:02d}  |  {join_name.upper()}  |  "
        f"label key {int(row['frame_id']):02d} (expected {expected_annotation_frame_id:02d})"
    )
    cv2.putText(header, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (229, 235, 225), 1, cv2.LINE_AA)
    panel = np.vstack((header, overlay))
    return cv2.resize(panel, (480, 296), interpolation=cv2.INTER_AREA)


def _write_alignment_png(
    output_path: Path,
    frames: dict[int, np.ndarray],
    swapped_rows: list[dict[str, str]],
    config: SyntheticSequenceConfig,
    sequence: SyntheticSequenceSpec,
) -> None:
    swapped_by_key = index_annotation_rows(swapped_rows, sequence.sequence_id, config.frames, config.fps)
    image_by_frame = {frame_id: frames[frame_id] for frame_id in (12, 22)}
    panels: list[np.ndarray] = []
    for frame_id in (12, 22):
        positional_row = swapped_rows[frame_id]
        keyed_row = swapped_by_key[(sequence.sequence_id, frame_id)]
        panels.append(
            _render_alignment_panel(
                image_by_frame[frame_id], positional_row, frame_id, "position", frame_id, config
            )
        )
        panels.append(
            _render_alignment_panel(
                image_by_frame[frame_id], keyed_row, frame_id, "composite-key", frame_id, config
            )
        )
    comparison = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), comparison):
        raise RuntimeError(f"OpenCV could not write comparison image: {output_path}")


def _write_duplicate_key_probe(
    output_dir: Path, rows: list[dict[str, str]], sequence: SyntheticSequenceSpec, config: SyntheticSequenceConfig
) -> str:
    duplicate = dict(next(row for row in rows if int(row["frame_id"]) == 22))
    injected_rows = [*rows, duplicate]
    injected_path = output_dir / "development_annotations_duplicate_frame22.csv"
    _write_csv(injected_path, ANNOTATION_FIELDS, injected_rows)
    try:
        # Reopen the corrupted local copy as the viewer would; the source CSV
        # remains untouched and the error is caught before frame composition.
        reopened_rows = read_annotation_rows(injected_path)
        index_annotation_rows(reopened_rows, sequence.sequence_id, config.frames, config.fps)
    except AnnotationAlignmentError as error:
        message = str(error)
    else:
        raise AssertionError("duplicate-key probe unexpectedly passed")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "duplicate_key_failure.txt").write_text(message + "\n", encoding="utf-8")
    return message


def _write_annotated_video(
    replay: Any,
    config: SyntheticSequenceConfig,
    output_path: Path,
    retain_frames: set[int] | None = None,
) -> tuple[int, dict[int, np.ndarray]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), float(config.fps), (config.width, config.height)
    )
    if not writer.isOpened():
        replay.close()
        raise RuntimeError(f"OpenCV could not create annotated preview video: {output_path}")
    retained: dict[int, np.ndarray] = {}
    decoded = 0
    try:
        for frame_id in range(config.frames):
            image, row = replay.read_frame(frame_id)
            overlay = render_m1_overlay(image, row, config.frames, config.fps, config.polygon_px)
            writer.write(overlay)
            decoded += 1
            if retain_frames and frame_id in retain_frames:
                retained[frame_id] = image.copy()
    finally:
        writer.release()
        replay.close()
    return decoded, retained


def _validate_reserved_sequence_once(config: SyntheticSequenceConfig, config_path: Path) -> dict[str, Any]:
    """Perform the single full, closed-configuration evaluation contract pass."""
    evaluation = next(item for item in config.sequences if item.partition == "evaluation")
    replay = open_annotation_alignment_replay(evaluation.sequence_id, config_path)
    decoded = 0
    try:
        for frame_id in range(config.frames):
            image, annotation = replay.read_frame(frame_id)
            if image.shape[:2] != (config.height, config.width):
                raise RuntimeError(f"reserved frame {frame_id} has an unexpected image size")
            if int(annotation["frame_id"]) != frame_id:
                raise AnnotationAlignmentError(f"reserved frame join failed at frame_id={frame_id}")
            decoded += 1
    finally:
        replay.close()
    return {"sequence_id": evaluation.sequence_id, "decoded_frames": decoded, "contract_passed": decoded == config.frames}


def run_headless(config_path: str | Path = DEFAULT_CONFIG, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    config_path = Path(config_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, generated = generate_dataset_assets(config_path)
    manifest_validation = validate_dataset_manifest(MANIFEST_PATH, PROJECT_ROOT)
    development = next(item for item in config.sequences if item.partition == "development")
    clean_rows = read_annotation_rows(PROJECT_ROOT / development.annotation_path)
    clean_path = output / "development_annotations_clean.csv"
    shuffled_path = output / "development_annotations_shuffled_12_22.csv"
    shutil.copyfile(PROJECT_ROOT / development.annotation_path, clean_path)
    shuffled_rows = swap_annotation_rows(clean_rows, 12, 22)
    _write_csv(shuffled_path, ANNOTATION_FIELDS, shuffled_rows)

    clean_comparison = compare_alignment_methods(
        clean_rows, clean_rows, development.sequence_id, config.frames, config.fps
    )
    shuffled_comparison = compare_alignment_methods(
        clean_rows, shuffled_rows, development.sequence_id, config.frames, config.fps
    )

    dev_replay = open_annotation_alignment_replay(development.sequence_id, config_path)
    decoded_dev, source_frames = _write_annotated_video(
        dev_replay, config, output / "development_reference_overlay.mp4", {12, 22}
    )
    reserved_contract = _validate_reserved_sequence_once(config, config_path)
    png_path = output / "frame12_frame22_alignment_comparison.png"
    _write_alignment_png(png_path, source_frames, shuffled_rows, config, development)
    csv_path = output / "development_alignment_comparison.csv"
    _write_alignment_csv(csv_path, shuffled_comparison)
    duplicate_error = _write_duplicate_key_probe(output, clean_rows, development, config)

    summary = {
        "workflow": "annotation_alignment",
        "source_type": "synthetic",
        "opencv": cv2.__version__,
        "configuration_path": str(config_path),
        "manifest_path": str(MANIFEST_PATH),
        "effective_config": {
            "width": config.width,
            "height": config.height,
            "fps": config.fps,
            "frame_count": config.frames,
            "zone_polygon_px": [list(point) for point in config.polygon_px],
            "annotation_join_key": ["sequence_id", "frame_id"],
        },
        "manifest_validation": manifest_validation,
        "sequences": generated,
        "development_replay_decoded_frames": decoded_dev,
        "reserved_evaluation_contract": reserved_contract,
        "alignment_results": {
            "clean_order": {
                "position_misaligned_frames": clean_comparison["position_misaligned_frames"],
                "position_misaligned_over_decoded": f"{clean_comparison['position_misaligned_frames']}/{config.frames}",
                "key_misaligned_frames": clean_comparison["key_misaligned_frames"],
                "key_misaligned_over_decoded": f"{clean_comparison['key_misaligned_frames']}/{config.frames}",
            },
            "swapped_complete_rows_12_22": {
                "position_misaligned_frames": shuffled_comparison["position_misaligned_frames"],
                "position_misaligned_over_decoded": f"{shuffled_comparison['position_misaligned_frames']}/{config.frames}",
                "key_misaligned_frames": shuffled_comparison["key_misaligned_frames"],
                "key_misaligned_over_decoded": f"{shuffled_comparison['key_misaligned_frames']}/{config.frames}",
                "misaligned_video_frames": [
                    row["frame_id"] for row in shuffled_comparison["per_frame"] if row["position_misaligned"]
                ],
                "errors_by_frame": shuffled_comparison["per_frame"],
            },
        },
        "duplicate_key_probe": {
            "injected_frame_id": 22,
            "rejected_before_overlay": True,
            "error": duplicate_error,
        },
        "evidence": {
            "comparison_png": str(png_path),
            "alignment_csv": str(csv_path),
            "clean_annotations_copy": str(clean_path),
            "shuffled_annotations_copy": str(shuffled_path),
            "duplicate_annotation_copy": str(output / "development_annotations_duplicate_frame22.csv"),
            "annotated_replay": str(output / "development_reference_overlay.mp4"),
            "duplicate_key_error": str(output / "duplicate_key_failure.txt"),
        },
        "expected_values_from_fixture_contract": {
            "clean_position_misaligned": "0/60",
            "clean_key_misaligned": "0/60",
            "shuffled_position_misaligned": "2/60",
            "shuffled_key_misaligned": "0/60",
            "frame_12_visibility": "VISIBLE",
            "frame_22_visibility": "NOT_OBSERVED",
        },
    }
    json_path = output / "run_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"annotation alignment: generated {len(config.sequences)} synthetic sequences; "
        f"{config.width}x{config.height}, {config.fps} fps, {config.frames} frames"
    )
    for clip in generated:
        print(
            f"  {clip['sequence_id']} seed={clip['seed']}: decoded/written={clip['frames_written']}, "
            f"visible={clip['visible_frames']}, NOT_OBSERVED={clip['not_observed_frames']}"
        )
    print(
        "Clean labels: position 0/60, composite key 0/60; "
        f"rows 12/22 swapped: position {shuffled_comparison['position_misaligned_frames']}/60, "
        f"composite key {shuffled_comparison['key_misaligned_frames']}/60"
    )
    print(f"Frame 12: {clean_rows[12]['visibility']} at {float(clean_rows[12]['timestamp_s']):.2f}s")
    print(f"Frame 22: {clean_rows[22]['visibility']} at {float(clean_rows[22]['timestamp_s']):.2f}s")
    print(f"Duplicate-key probe: {duplicate_error}")
    print(f"Comparison PNG: {png_path}")
    print(f"Comparison CSV: {csv_path}")
    print(f"Summary JSON: {json_path}")
    return summary


def run_interactive(
    sequence_id: str | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
) -> int:
    config = load_sequence_config(config_path)
    if sequence_id is None:
        sequence_id = next(item for item in config.sequences if item.partition == "development").sequence_id
    sequence = next((item for item in config.sequences if item.sequence_id == sequence_id), None)
    if sequence is None:
        raise KeyError(f"unknown annotation alignment sequence_id: {sequence_id}")
    if not Path(sequence.video_path).is_absolute():
        video_path = PROJECT_ROOT / sequence.video_path
    else:
        video_path = Path(sequence.video_path)
    annotation_path = Path(sequence.annotation_path)
    if not annotation_path.is_absolute():
        annotation_path = PROJECT_ROOT / annotation_path
    if not video_path.is_file() or not annotation_path.is_file():
        generate_dataset_assets(config_path)

    replay = open_annotation_alignment_replay(sequence_id, config_path)
    frame_id = 0
    paused = False
    window_name = f"MineSafe Vision | annotation alignment | {sequence_id}"
    try:
        while True:
            image, row = replay.read_frame(frame_id)
            view = render_m1_overlay(image, row, replay.config.frames, replay.config.fps, replay.config.polygon_px)
            cv2.imshow(window_name, view)
            delay = 0 if paused else max(1, round(1000 / replay.config.fps))
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("n"), ord(".")) and paused:
                frame_id = min(frame_id + 1, replay.config.frames - 1)
            elif key == ord("r"):
                replay.close()
                generate_dataset_assets(config_path)
                replay = open_annotation_alignment_replay(sequence_id, config_path)
                frame_id = 0
                paused = False
            elif not paused:
                if frame_id + 1 >= replay.config.frames:
                    paused = True
                else:
                    frame_id += 1
    finally:
        replay.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--headless", action="store_true", help="generate clips and export evidence without a window")
    parser.add_argument("--sequence-id", help="sequence to show interactively; default is the development sequence")
    args = parser.parse_args(argv)
    if args.manifest.resolve() != MANIFEST_PATH.resolve():
        parser.error("annotation alignment currently uses the project's shared data/manifests/sequence_manifest.yaml")
    if args.headless:
        run_headless(args.config, args.output_dir)
        return 0
    return run_interactive(args.sequence_id, args.config)


if __name__ == "__main__":
    raise SystemExit(main())
