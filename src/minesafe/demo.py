"""Interactive and headless entry points for F01."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from minesafe.exporter import export_replay
from minesafe.replay import ReplaySession


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "demo.yaml"
DEFAULT_VIDEO = PROJECT_ROOT / "artifacts" / "demo.mp4"
DEFAULT_CSV = PROJECT_ROOT / "artifacts" / "demo.csv"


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
    title = "MineSafe Vision | F01 synthetic replay"
    paused = False
    cached_image: np.ndarray | None = None
    cached_frame = -1

    while True:
        if not paused:
            if session.next_index >= session.config.frames:
                paused = True
            else:
                result = session.process(session.next_index)
                cached_image = result.image_bgr
                cached_frame = result.frame_index
        if cached_image is None:
            continue
        cv2.imshow(title, cached_image)
        key = cv2.waitKey(0 if paused else max(1, round(1000 / session.config.fps))) & 0xFF
        if key in (ord("q"), 27):
            break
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
