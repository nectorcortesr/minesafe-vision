"""Interactive and headless entry points for synthetic scene replay."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from minesafe.replay.exporter import export_replay
from minesafe.replay.pipeline import ReplaySession


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "replay" / "synthetic_demo.yaml"
DEFAULT_VIDEO = PROJECT_ROOT / "artifacts" / "replay" / "demo" / "synthetic_mine.mp4"
DEFAULT_CSV = PROJECT_ROOT / "artifacts" / "replay" / "demo" / "per_frame_metrics.csv"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineSafe Vision synthetic exclusion-zone replay")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML replay config (read again when the replay resets)")
    parser.add_argument("--headless", action="store_true", help="export MP4 and CSV without opening a window")
    parser.add_argument("--missing-frame", type=int, default=None, metavar="N", help="omit the simulated detection at frame N (for example: 25)")
    parser.add_argument("--output", type=Path, default=DEFAULT_VIDEO, help="MP4 export path in headless mode")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="CSV export path in headless mode")
    return parser.parse_args()


def _percentile95_from_csv(csv_path: Path, field: str) -> float:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        values = [float(row[field]) for row in csv.DictReader(handle)]
    return float(np.percentile(values, 95))


def run_headless(config_path: Path, missing_frame: int | None, video_path: Path, csv_path: Path) -> int:
    session = ReplaySession(config_path, missing_frame_override=missing_frame)
    results = export_replay(session, video_path, csv_path)
    inside_frames = [result.frame_index for result in results if result.status.value == "INSIDE"]
    p95_rule = _percentile95_from_csv(csv_path, "rule_latency_ms")
    p95_overlay = _percentile95_from_csv(csv_path, "overlay_latency_ms")
    p95_total = _percentile95_from_csv(csv_path, "stage_latency_ms")
    print(f"Exported {len(results)} frames at {session.config.fps} fps ({session.config.width}x{session.config.height})")
    print(f"MP4: {video_path}")
    print(f"CSV: {csv_path}")
    print(f"First INSIDE frame: {inside_frames[0] if inside_frames else 'none'}")
    print(f"Rule latency p95: {p95_rule:.6f} ms")
    print(f"Overlay latency p95: {p95_overlay:.6f} ms")
    print(f"Rule + overlay latency p95: {p95_total:.6f} ms")
    if missing_frame is not None:
        matching = next((result for result in results if result.frame_index == missing_frame), None)
        print(f"Missing-detection frame {missing_frame}: {matching.status.value if matching else 'outside replay'}")
    return 0


def run_interactive(config_path: Path, missing_frame: int | None) -> int:
    session = ReplaySession(config_path, missing_frame_override=missing_frame)
    from minesafe.camera.reprojection_diagnostic import DEFAULT_CONFIG as CAMERA_CONFIG, load_diagnostic_config
    from minesafe.visualization.camera_reprojection import CalibrationViewer

    camera_viewer = CalibrationViewer(CAMERA_CONFIG, load_diagnostic_config(CAMERA_CONFIG))
    title = "MineSafe Vision | Perception Workbench"
    paused = False
    camera_mode = False
    ground_mode = False
    ground_selection = "B"
    pose_mode = False
    pose_selection = "B"
    from minesafe.geometry.pose_sensitivity import load_config as load_pose_config, render as render_pose
    pose_config = load_pose_config()
    cached_image: np.ndarray | None = None
    cached_frame = -1

    while True:
        if not paused and not camera_mode and not ground_mode and not pose_mode:
            if session.next_index >= session.config.frames:
                paused = True
            else:
                result = session.process(session.next_index)
                cached_image = result.image_bgr
                cached_frame = result.frame_index
        if cached_image is None and not camera_mode and not ground_mode and not pose_mode:
            continue
        if pose_mode:
            image = render_pose(pose_config, pose_selection)
        elif ground_mode:
            from minesafe.geometry.footpoint_projection import render, load_height
            image = render(load_height(), ground_selection)
        elif camera_mode:
            image = camera_viewer.render_current()
            cv2.putText(image, "K: return to replay", (image.shape[1] - 190, image.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (228, 237, 235), 1, cv2.LINE_AA)
        else:
            image = cached_image.copy()
            cv2.putText(image, "SPACE pause | N step | K camera | G ground | H pose | R restart | Q quit", (12, image.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (232, 237, 228), 1, cv2.LINE_AA)
        cv2.imshow(title, image)
        key = cv2.waitKey(0 if paused or camera_mode or ground_mode or pose_mode else max(1, round(1000 / session.config.fps))) & 0xFF
        if key in (ord("q"), 27):
            break
        if pose_mode:
            if key == ord("h"):
                pose_mode = False
                paused = True
            elif key in (ord("a"), ord("b")):
                pose_selection = chr(key).upper()
            elif key == ord("r"):
                pose_config = load_pose_config()
            continue
        if key == ord("h"):
            pose_mode = True
            paused = True
            continue
        if ground_mode:
            if key == ord("g"):
                ground_mode = False
                paused = True
            elif key in (ord("a"), ord("b")):
                ground_selection = chr(key).upper()
            continue
        if key == ord("g"):
            ground_mode = True
            paused = True
            continue
        if camera_mode:
            if key == ord("k"):
                camera_mode = False
                paused = True
            elif key in (ord("a"), ord("b"), ord("c")):
                camera_viewer.set_mode({ord("a"): "A_PINHOLE", ord("b"): "B_CONFIGURED", ord("c"): "C_MISMATCHED"}[key])
            elif key == ord("r"):
                camera_viewer.reload()
            continue
        if key == ord("k"):
            camera_mode = True
            paused = True
            continue
        if key == ord(" "):
            paused = not paused
        elif key in (ord("n"), ord(".")) and paused:
            next_index = min(cached_frame + 1, session.config.frames - 1)
            result = session.process(next_index)
            cached_image = result.image_bgr
            cached_frame = result.frame_index
            paused = True
        elif key == ord("r"):
            session.reset()
            cached_image = None
            cached_frame = -1
            paused = False
    cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = _parse_args()
    if args.headless:
        return run_headless(args.config, args.missing_frame, args.output, args.csv)
    return run_interactive(args.config, args.missing_frame)


if __name__ == "__main__":
    raise SystemExit(main())
