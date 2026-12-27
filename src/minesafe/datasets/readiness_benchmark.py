"""DatasetReadiness dataset-manifest validation and reproducible frame evidence export."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import yaml

from minesafe.datasets.manifest import ManifestValidationError, validate_dataset_manifest
from minesafe.perception.synthetic_tracks import SyntheticTrackingSource, load_tracking_config
from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.event_benchmark import main as event_main
from minesafe.evaluation.temporal_events import evaluate_all_policies
from minesafe.replay.event_fixture import (
    EventReplayFixture,
    build_reference_states,
    build_rule_input,
    load_event_config,
)
from minesafe.visualization.temporal_events import TemporalEventViewer


DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "sequence_manifest.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "datasets" / "readiness"


def write_synthetic_annotations(project_root: Path = PROJECT_ROOT) -> dict[str, int]:
    """Regenerate the small committed annotation tables from their simulators."""
    annotation_dir = project_root / "data" / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)

    event_config = load_event_config(project_root / "configs" / "evaluation" / "temporal_regression.yaml")
    reference_states = build_reference_states(event_config)
    event_path = annotation_dir / "event_reference.csv"
    with event_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["clip_id", "frame", "timestamp_s", "reference_state"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame, state in enumerate(reference_states):
            writer.writerow(
                {
                    "clip_id": "event-zone-crossings-v1",
                    "frame": frame,
                    "timestamp_s": f"{frame / event_config.fps:.3f}",
                    "reference_state": state.value,
                }
            )

    tracking_config = load_tracking_config(project_root / "configs" / "perception" / "tracking_benchmark.yaml")
    source = SyntheticTrackingSource(tracking_config, tracking_config.scenarios["nominal"], (79, 167, 209))
    tracking_path = annotation_dir / "tracking_nominal_reference.csv"
    with tracking_path.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "clip_id", "frame", "timestamp_s", "object_id", "visible",
            "bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px", "foot_x_px", "foot_y_px",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame_index in range(tracking_config.frames):
            source_frame = source.frame(frame_index)
            for person in source_frame.references:
                bbox = person.bbox_xyxy or (None, None, None, None)
                footpoint = person.footpoint_px or (None, None)
                writer.writerow(
                    {
                        "clip_id": "tracking-haul-truck-occlusion-v1",
                        "frame": frame_index,
                        "timestamp_s": f"{source_frame.timestamp_s:.3f}",
                        "object_id": person.identity,
                        "visible": str(person.visible).lower(),
                        "bbox_x1_px": bbox[0],
                        "bbox_y1_px": bbox[1],
                        "bbox_x2_px": bbox[2],
                        "bbox_y2_px": bbox[3],
                        "foot_x_px": footpoint[0],
                        "foot_y_px": footpoint[1],
                    }
                )
    return {event_path.name: len(reference_states), tracking_path.name: tracking_config.frames * len(tracking_config.scenarios["nominal"].start_points)}


def _write_event_evidence(clip: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    config_path = PROJECT_ROOT / clip["source_config_path"]
    effective_config_path = output_dir / "effective_event_config.yaml"
    shutil.copyfile(config_path, effective_config_path)
    event_output = output_dir / "event_replay"
    status = event_main(["--headless", "--config", str(effective_config_path), "--output-dir", str(event_output)])
    if status != 0:
        raise RuntimeError(f"Event headless replay returned status {status}")

    config = load_event_config(effective_config_path)
    rule_states = build_rule_input(config)
    reference_states = build_reference_states(config)
    results = evaluate_all_policies(config, rule_states)
    required_n = 2
    if required_n not in results:
        raise ValueError("DatasetReadiness Event evidence configuration must include N=2")
    result = results[required_n]
    timeline = result.timeline
    annotation_path = PROJECT_ROOT / clip["annotation_path"]
    with annotation_path.open("r", encoding="utf-8", newline="") as handle:
        annotations = {int(row["frame"]): row for row in csv.DictReader(handle)}

    evidence_csv = output_dir / "readiness_event_frame_evidence.csv"
    fields = [
        "clip_id", "session_id", "partition", "frame", "video_timestamp_s",
        "effective_config_path", "confirmation_frames", "annotation_path", "annotation_frame",
        "reference_state", "rule_input_state", "first_indication", "alert_confirmation",
        "alert_active", "alert_id",
    ]
    with evidence_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame in range(config.frames):
            annotation = annotations.get(frame)
            if annotation is None:
                raise ValueError(f"No simulator reference annotation exists for frame {frame}")
            writer.writerow(
                {
                    "clip_id": clip["clip_id"],
                    "session_id": clip["session_id"],
                    "partition": clip["partition"],
                    "frame": frame,
                    "video_timestamp_s": f"{frame / config.fps:.3f}",
                    "effective_config_path": str(effective_config_path.relative_to(PROJECT_ROOT)),
                    "confirmation_frames": required_n,
                    "annotation_path": str(annotation_path.relative_to(PROJECT_ROOT)),
                    "annotation_frame": annotation["frame"],
                    "reference_state": annotation["reference_state"],
                    "rule_input_state": rule_states[frame].value,
                    "first_indication": timeline[frame].first_indication,
                    "alert_confirmation": timeline[frame].confirmation,
                    "alert_active": timeline[frame].alert_active,
                    "alert_id": timeline[frame].alert_id or "",
                }
            )

    evidence_frame = 33
    scene = EventReplayFixture(config)
    alert = next(item for item in result.alerts if item.confirmation_frame == evidence_frame)
    image = TemporalEventViewer().render(evidence_frame, config, scene, results, (required_n, alert))
    annotation = annotations[evidence_frame]
    cv2.putText(
        image,
        f"DatasetReadiness EVIDENCE | clip={clip['clip_id']} | frame={evidence_frame} | video t={evidence_frame/config.fps:.2f}s | effective N=2",
        (27, 111),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (120, 232, 190),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"ANNOTATION LINK | {annotation_path.relative_to(PROJECT_ROOT)} row frame={annotation['frame']} state={annotation['reference_state']} | input={rule_states[evidence_frame].value} | NOT_OBSERVED=[42,47)",
        (27, 765),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.30,
        (120, 232, 190),
        1,
        cv2.LINE_AA,
    )
    png_path = output_dir / "readiness_event_frame33_evidence.png"
    if not cv2.imwrite(str(png_path), image):
        raise RuntimeError(f"Could not save DatasetReadiness evidence PNG: {png_path}")

    return {
        "clip_id": clip["clip_id"],
        "session_id": clip["session_id"],
        "frame": evidence_frame,
        "video_timestamp_s": evidence_frame / config.fps,
        "reference_state": annotation["reference_state"],
        "rule_input_state": rule_states[evidence_frame].value,
        "alert_confirmation": timeline[evidence_frame].confirmation,
        "confirmation_frames": [alert.confirmation_frame for alert in result.alerts],
        "observable_frames": result.observable_frames,
        "not_observed_frames": sum(state == ZoneState.NOT_OBSERVED for state in rule_states),
        "effective_config_path": str(effective_config_path.relative_to(PROJECT_ROOT)),
        "annotation_path": str(annotation_path.relative_to(PROJECT_ROOT)),
        "annotation_row_frame": annotation["frame"],
        "outputs": {
            "evidence_png": str(png_path.relative_to(PROJECT_ROOT)),
            "frame_evidence_csv": str(evidence_csv.relative_to(PROJECT_ROOT)),
            "event_csv": str((event_output / "event_events.csv").relative_to(PROJECT_ROOT)),
            "state_csv": str((event_output / "event_state_stream.csv").relative_to(PROJECT_ROOT)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--write-annotations", action="store_true", help="regenerate committed synthetic reference CSVs")
    parser.add_argument("--validate-only", action="store_true", help="validate the manifest without replay exports")
    args = parser.parse_args(argv)
    if args.write_annotations:
        rows = write_synthetic_annotations()
        print(f"Regenerated simulator reference annotations: {rows}")
    try:
        validation = validate_dataset_manifest(args.manifest, PROJECT_ROOT)
    except ManifestValidationError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(validation, indent=2))
    if args.validate_only:
        return 0

    with args.manifest.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    event_clip = next(
        clip for clip in manifest["clips"]
        if clip.get("available") is True and clip.get("source_type") == "synthetic"
        and clip.get("source_config_path") == "configs/evaluation/temporal_regression.yaml"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = _write_event_evidence(event_clip, args.output_dir)
    with (args.output_dir / "readiness_evidence_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump({"dataset_validation": validation, "evidence": summary}, handle, indent=2)
    print(
        "DatasetReadiness replay: N=2 confirmations at frames 11 and 33; "
        f"evidence frame {summary['frame']} at {summary['video_timestamp_s']:.2f}s; "
        f"observable {summary['observable_frames']}/60; NOT_OBSERVED {summary['not_observed_frames']} frames"
    )
    print(f"Evidence: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
