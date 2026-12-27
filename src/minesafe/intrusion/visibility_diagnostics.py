"""visibility diagnostics: frame-level visibility diagnostics for the annotation alignment replay."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from minesafe.datasets.annotation_reader import (
    AnnotationAlignmentError,
    MANIFEST_PATH,
    PROJECT_ROOT,
    AnnotatedSequenceReplay,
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
from minesafe.visualization.annotation_alignment import render_visibility_diagnostic


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "intrusion" / "visibility"
VISIBLE = "VISIBLE"
NOT_OBSERVED = "NOT_OBSERVED"


def visibility_by_frame(replay: AnnotatedSequenceReplay) -> list[str]:
    """Return reference states ordered by video key, independent of CSV row order."""
    return [
        replay.annotations_by_key[(replay.sequence.sequence_id, frame_id)]["visibility"]
        for frame_id in range(replay.config.frames)
    ]


def find_visibility_transitions(
    states: list[str], fps: int
) -> dict[str, dict[str, int | float]]:
    """Find the first visible-to-hidden and hidden-to-visible transitions."""
    transitions: dict[str, dict[str, int | float]] = {}
    for frame_id in range(1, len(states)):
        previous, current = states[frame_id - 1], states[frame_id]
        name: str | None = None
        if previous == VISIBLE and current == NOT_OBSERVED:
            name = "first_occlusion"
        elif previous == NOT_OBSERVED and current == VISIBLE:
            name = "first_recovery"
        if name is not None and name not in transitions:
            transitions[name] = {
                "frame_id": frame_id,
                "video_time_s": frame_id / fps,
                "previous_frame_id": frame_id - 1,
                "next_frame_id": min(frame_id + 1, len(states) - 1),
                "visibility_before": previous,
                "visibility_after": current,
            }
    return transitions


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"OpenCV could not write {path}")


def _open_with_annotation_copy(
    sequence_id: str,
    config_path: str | Path,
    manifest_path: str | Path,
    annotation_copy: Path,
    scratch_dir: Path,
) -> AnnotatedSequenceReplay:
    """Run the normal manifest/config reader against one isolated CSV copy."""
    with tempfile.TemporaryDirectory(prefix="m1-d02-reader-", dir=scratch_dir) as scratch:
        scratch_path = Path(scratch)
        with Path(config_path).open("r", encoding="utf-8") as handle:
            config_doc = yaml.safe_load(handle) or {}
        raw_sequence = next(
            item for item in config_doc["sequences"] if item["sequence_id"] == sequence_id
        )
        raw_sequence["annotation_path"] = str(annotation_copy.resolve())
        temporary_config = scratch_path / "config.yaml"
        temporary_config.write_text(yaml.safe_dump(config_doc, sort_keys=False), encoding="utf-8")

        with Path(manifest_path).open("r", encoding="utf-8") as handle:
            manifest_doc = yaml.safe_load(handle) or {}
        manifest_sequence = next(
            item for item in manifest_doc["clips"] if item.get("sequence_id") == sequence_id
        )
        manifest_sequence["annotation_path"] = str(annotation_copy.resolve())
        temporary_manifest = scratch_path / "manifest.yaml"
        temporary_manifest.write_text(yaml.safe_dump(manifest_doc, sort_keys=False), encoding="utf-8")
        return open_annotation_alignment_replay(
            sequence_id,
            temporary_config,
            temporary_manifest,
            project_root=PROJECT_ROOT,
        )


def _draw_section_header(width: int, title: str, details: str) -> np.ndarray:
    header = np.full((42, width, 3), (24, 32, 34), dtype=np.uint8)
    cv2.putText(header, title, (10, 18), cv2.FONT_HERSHEY_DUPLEX, 0.48, (236, 240, 229), 1, cv2.LINE_AA)
    cv2.putText(header, details, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 204, 194), 1, cv2.LINE_AA)
    return header


def _compose_transition_contact_sheet(
    frames: dict[int, np.ndarray],
    replay: AnnotatedSequenceReplay,
    states: list[str],
    transitions: dict[str, dict[str, int | float]],
) -> np.ndarray:
    groups: list[np.ndarray] = []
    view_width = 480
    for transition_name, title in (
        ("first_occlusion", "FIRST OCCLUSION"),
        ("first_recovery", "FIRST RECOVERY"),
    ):
        event = transitions[transition_name]
        transition_frame = int(event["frame_id"])
        frame_ids = [int(event["previous_frame_id"]), transition_frame, int(event["next_frame_id"])]
        section_width = view_width * 2 + 12
        group = [_draw_section_header(
            section_width,
            f"{title}  |  FRAME {transition_frame:02d}  |  {float(event['video_time_s']):.2f}s",
            f"{event['visibility_before']} -> {event['visibility_after']}  |  neighboring decoded frames",
        )]
        for frame_id in frame_ids:
            row = replay.annotations_by_key[(replay.sequence.sequence_id, frame_id)]
            group.append(
                render_visibility_diagnostic(
                    frames[frame_id],
                    row,
                    replay.config.frames,
                    replay.config.fps,
                    replay.config.polygon_px,
                    states,
                    frame_id,
                    view_width=view_width,
                )
            )
        groups.append(np.vstack(group))
    return np.vstack(groups)


def _ensure_source_data(config: SyntheticSequenceConfig) -> None:
    for sequence in config.sequences:
        video_path = Path(sequence.video_path)
        annotation_path = Path(sequence.annotation_path)
        if not video_path.is_absolute():
            video_path = PROJECT_ROOT / video_path
        if not annotation_path.is_absolute():
            annotation_path = PROJECT_ROOT / annotation_path
        if not video_path.is_file() or not annotation_path.is_file():
            for item in config.sequences:
                generate_sequence_assets(config, item)
            return


def run_headless(
    config_path: str | Path = DEFAULT_CONFIG,
    manifest_path: str | Path = MANIFEST_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_sequence_config(config_path)
    sequence = next(item for item in config.sequences if item.partition == "development")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _ensure_source_data(config)

    replay = open_annotation_alignment_replay(sequence.sequence_id, config_path, manifest_path)
    clean_rows = read_annotation_rows(replay.annotation_path)
    states = visibility_by_frame(replay)
    transitions = find_visibility_transitions(states, config.fps)
    if "first_occlusion" not in transitions or "first_recovery" not in transitions:
        replay.close()
        raise ValueError("development labels must contain a visible/NOT_OBSERVED/visible sequence")

    selected_frames = {
        frame_id
        for event in transitions.values()
        for frame_id in (int(event["previous_frame_id"]), int(event["frame_id"]), int(event["next_frame_id"]))
    }
    selected_frames.add(12)  # Hold the visible frame used by the isolated label-edit experiment.
    source_frames: dict[int, np.ndarray] = {}
    decoded_frames = 0
    try:
        for frame_id in range(config.frames):
            image, _ = replay.read_frame(frame_id)
            decoded_frames += 1
            if frame_id in selected_frames:
                source_frames[frame_id] = image
    finally:
        replay.close()

    timeline_rows = [
        {
            "sequence_id": sequence.sequence_id,
            "frame_id": frame_id,
            "video_time_s": f"{frame_id / config.fps:.3f}",
            "visibility": state,
            "origin": "SIMULATOR_REFERENCE",
        }
        for frame_id, state in enumerate(states)
    ]
    timeline_csv = output / "visibility_timeline.csv"
    _write_csv(
        timeline_csv,
        timeline_rows,
        ("sequence_id", "frame_id", "video_time_s", "visibility", "origin"),
    )

    shuffled_rows = swap_annotation_rows(clean_rows, 12, 22)
    shuffled_csv = output / "development_annotations_shuffled_12_22.csv"
    _write_csv(shuffled_csv, shuffled_rows, ANNOTATION_FIELDS)
    shuffled_replay = _open_with_annotation_copy(
        sequence.sequence_id, config_path, manifest_path, shuffled_csv, output
    )
    try:
        shuffled_states = visibility_by_frame(shuffled_replay)
    finally:
        shuffled_replay.close()
    row_order_changes = [
        frame_id for frame_id, (clean, shuffled) in enumerate(zip(states, shuffled_states)) if clean != shuffled
    ]

    missing_rows = [dict(row) for row in clean_rows if int(row["frame_id"]) != 22]
    missing_csv = output / "development_annotations_missing_frame22.csv"
    _write_csv(missing_csv, missing_rows, ANNOTATION_FIELDS)
    try:
        missing_replay = _open_with_annotation_copy(
            sequence.sequence_id, config_path, manifest_path, missing_csv, output
        )
    except AnnotationAlignmentError as error:
        missing_error = str(error)
    else:
        missing_replay.close()
        raise AssertionError("reader unexpectedly accepted an annotation table with frame 22 missing")
    (output / "missing_annotation_error.txt").write_text(missing_error + "\n", encoding="utf-8")

    manual_rows = [dict(row) for row in clean_rows]
    visible_row = next(row for row in manual_rows if int(row["frame_id"]) == 12)
    visible_row["visibility"] = NOT_OBSERVED
    for field in ("bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px"):
        visible_row[field] = ""
    manual_csv = output / "development_annotations_frame12_not_observed.csv"
    _write_csv(manual_csv, manual_rows, ANNOTATION_FIELDS)
    manual_replay = _open_with_annotation_copy(
        sequence.sequence_id, config_path, manifest_path, manual_csv, output
    )
    try:
        manual_image, manual_row = manual_replay.read_frame(12)
        manual_states = visibility_by_frame(manual_replay)
        video_unchanged = bool(np.array_equal(source_frames[12], manual_image))
        manual_view = render_visibility_diagnostic(
            manual_image,
            manual_row,
            config.frames,
            config.fps,
            config.polygon_px,
            manual_states,
            12,
            view_width=560,
        )
        _write_image(output / "manual_reference_visibility_change.png", manual_view)
    finally:
        manual_replay.close()
    manual_state_changes = [
        frame_id for frame_id, (clean, altered) in enumerate(zip(states, manual_states)) if clean != altered
    ]

    # Reopen the clean stream after the experiments so every transition panel
    # uses the canonical labels and video pixels.
    clean_replay = open_annotation_alignment_replay(sequence.sequence_id, config_path, manifest_path)
    try:
        png = _compose_transition_contact_sheet(source_frames, clean_replay, states, transitions)
    finally:
        clean_replay.close()
    transition_png = output / "visibility_transition_frames.png"
    _write_image(transition_png, png)

    summary = {
        "workflow": "visibility_diagnostics",
        "source_type": "synthetic",
        "sequence_id": sequence.sequence_id,
        "decoded_frames": decoded_frames,
        "fps": config.fps,
        "frame_count": config.frames,
        "video_path": str(replay.video_path),
        "annotation_path": str(replay.annotation_path),
        "transitions": transitions,
        "row_reorder_check": {
            "rows_exchanged": [12, 22],
            "visibility_changes": len(row_order_changes),
            "changed_frame_ids": row_order_changes,
            "passed": not row_order_changes,
        },
        "missing_row_check": {
            "removed_frame_id": 22,
            "reader_rejected_before_display": True,
            "error": missing_error,
        },
        "manual_reference_change": {
            "frame_id": 12,
            "timestamp_s": 12 / config.fps,
            "visibility_before": states[12],
            "visibility_after": manual_states[12],
            "video_pixels_unchanged": video_unchanged,
            "timeline_changed_frame_ids": manual_state_changes,
            "interpretation": "Only the simulator reference label changed; the encoded video frame is unchanged.",
        },
        "evidence": {
            "timeline_csv": str(timeline_csv),
            "transition_png": str(transition_png),
            "shuffled_annotation_copy": str(shuffled_csv),
            "missing_annotation_copy": str(missing_csv),
            "missing_row_error": str(output / "missing_annotation_error.txt"),
            "manual_annotation_copy": str(manual_csv),
            "manual_change_png": str(output / "manual_reference_visibility_change.png"),
        },
    }
    summary_path = output / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    occlusion = transitions["first_occlusion"]
    recovery = transitions["first_recovery"]
    print(f"visibility diagnostics: decoded {decoded_frames}/{config.frames} frames at {config.fps} FPS")
    print(
        f"First occlusion: frame {occlusion['frame_id']} at {float(occlusion['video_time_s']):.2f}s "
        f"({occlusion['visibility_before']} -> {occlusion['visibility_after']})"
    )
    print(
        f"First recovery: frame {recovery['frame_id']} at {float(recovery['video_time_s']):.2f}s "
        f"({recovery['visibility_before']} -> {recovery['visibility_after']})"
    )
    print(f"Reordered rows 12/22: visibility changes={len(row_order_changes)}/60")
    print(f"Deleted frame 22: {missing_error}")
    print(
        f"Manual frame-12 label edit: {states[12]} -> {manual_states[12]}, "
        f"video pixels unchanged={video_unchanged}"
    )
    print(f"Timeline CSV: {timeline_csv}")
    print(f"Transition PNG: {transition_png}")
    print(f"Summary JSON: {summary_path}")
    return summary


def run_interactive(
    sequence_id: str | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
    manifest_path: str | Path = MANIFEST_PATH,
) -> int:
    config = load_sequence_config(config_path)
    if sequence_id is None:
        sequence_id = next(item for item in config.sequences if item.partition == "development").sequence_id
    sequence = next((item for item in config.sequences if item.sequence_id == sequence_id), None)
    if sequence is None:
        raise KeyError(f"unknown visibility diagnostics sequence_id: {sequence_id}")
    _ensure_source_data(config)
    replay = open_annotation_alignment_replay(sequence_id, config_path, manifest_path)
    states = visibility_by_frame(replay)
    frame_id = 0
    paused = False
    window_name = f"MineSafe Vision | visibility diagnostics | {sequence_id}"
    try:
        while True:
            image, row = replay.read_frame(frame_id)
            view = render_visibility_diagnostic(
                image,
                row,
                replay.config.frames,
                replay.config.fps,
                replay.config.polygon_px,
                states,
                frame_id,
            )
            cv2.imshow(window_name, view)
            key = cv2.waitKey(0 if paused else max(1, round(1000 / replay.config.fps))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("n"), ord(".")) and paused:
                frame_id = min(frame_id + 1, replay.config.frames - 1)
            elif key == ord("r"):
                replay.close()
                config = load_sequence_config(config_path)
                for item in config.sequences:
                    generate_sequence_assets(config, item)
                replay = open_annotation_alignment_replay(sequence_id, config_path, manifest_path)
                states = visibility_by_frame(replay)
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
    parser.add_argument("--headless", action="store_true", help="export transition evidence without a window")
    parser.add_argument("--sequence-id", help="sequence for the interactive viewer; default is development")
    args = parser.parse_args(argv)
    if args.headless:
        run_headless(args.config, args.manifest, args.output_dir)
        return 0
    return run_interactive(args.sequence_id, args.config, args.manifest)


if __name__ == "__main__":
    raise SystemExit(main())
