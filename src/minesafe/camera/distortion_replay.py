"""Distortion synthetic radial-distortion replay, evaluation, and export."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import cv2
import yaml

from minesafe.camera.distortion import PointCorrection, RadialDistortionModel
from minesafe.replay.frame_source import SyntheticMineFrameSource
from minesafe.geometry.polygon import point_in_polygon_inclusive
from minesafe.domain.models import ZoneStatus


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "camera" / "distortion_replay.yaml"
DEFAULT_CSV = PROJECT_ROOT / "artifacts" / "camera" / "distortion" / "per_frame_metrics.csv"
DEFAULT_PNG = PROJECT_ROOT / "artifacts" / "camera" / "distortion" / "frame_20_comparison.png"
DEFAULT_EVIDENCE = PROJECT_ROOT / "artifacts" / "camera" / "distortion" / "exit_window_frames_18_22.png"
CSV_FIELDS = (
    "frame",
    "video_time_s",
    "ideal_x_px",
    "ideal_y_px",
    "distorted_x_px",
    "distorted_y_px",
    "corrected_x_px",
    "corrected_y_px",
    "ideal_status",
    "baseline_status",
    "corrected_status",
    "distortion_error_px",
    "corrected_error_px",
    "reprojection_residual_px",
    "correction_iterations",
    "k1",
)


@dataclass(frozen=True)
class DistortionConfig:
    width: int
    height: int
    fps: int
    frames: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    correction_tolerance_px: float
    max_iterations: int
    zone_name: str
    vertices_px: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class DistortionFrame:
    frame_index: int
    video_time_s: float
    ideal_bgr: object
    distorted_bgr: object
    corrected_bgr: object
    ideal_point_px: tuple[float, float]
    distorted_point_px: tuple[float, float]
    correction: PointCorrection
    ideal_status: ZoneStatus
    baseline_status: ZoneStatus
    corrected_status: ZoneStatus
    distortion_error_px: float
    corrected_error_px: float


def load_distortion_config(path: str | Path) -> DistortionConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    camera = data.get("camera", {})
    zone = data.get("zone", {})
    vertices = tuple((float(point[0]), float(point[1])) for point in zone.get("vertices_px", []))
    if len(vertices) < 3:
        raise ValueError("zone.vertices_px must contain at least three points")
    config = DistortionConfig(
        width=int(replay.get("width", 640)),
        height=int(replay.get("height", 360)),
        fps=int(replay.get("fps", 20)),
        frames=int(replay.get("frames", 40)),
        fx=float(camera.get("fx", 400.0)),
        fy=float(camera.get("fy", 400.0)),
        cx=float(camera.get("cx", 320.0)),
        cy=float(camera.get("cy", 180.0)),
        k1=float(camera.get("k1", -0.30)),
        correction_tolerance_px=float(camera.get("correction_tolerance_px", 1e-6)),
        max_iterations=int(camera.get("max_iterations", 50)),
        zone_name=str(zone.get("name", "Exclusion zone")),
        vertices_px=vertices,
    )
    if min(config.width, config.height, config.fps, config.frames, config.fx, config.fy) <= 0:
        raise ValueError("Replay dimensions, fps, frame count, and focal lengths must be positive")
    return config


class DistortionReplay:
    """Replay the ideal, lens-distorted, and corrected view of one scene."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG) -> None:
        self.config_path = Path(config_path)
        self.reset()

    def reset(self) -> None:
        # Reload k1 and all replay parameters on each restart.
        self.config = load_distortion_config(self.config_path)
        self.source = SyntheticMineFrameSource(self.config.width, self.config.height)
        self.camera = RadialDistortionModel(
            self.config.fx,
            self.config.fy,
            self.config.cx,
            self.config.cy,
            self.config.k1,
            image_size=(self.config.width, self.config.height),
            max_iterations=self.config.max_iterations,
        )
        self.next_index = 0

    def process(self, frame_index: int) -> DistortionFrame:
        ideal_point = (float(440 + 4 * frame_index), 180.0)
        ideal_frame = self.source.read(
            frame_index,
            pedestrian_footpoint_px=(int(ideal_point[0]), int(ideal_point[1])),
        )
        distorted_point = self.camera.distort_point(ideal_point)
        correction = self.camera.correct_point(
            distorted_point,
            tolerance_px=self.config.correction_tolerance_px,
            max_iterations=self.config.max_iterations,
        )
        distorted_frame = self.camera.distort_image(ideal_frame)
        corrected_frame = self.camera.undistort_image(distorted_frame)
        vertices = self.config.vertices_px
        ideal_status = _classify(ideal_point, vertices)
        # Deliberate baseline bug: distorted coordinates are tested against an ideal polygon.
        baseline_status = _classify(distorted_point, vertices)
        corrected_status = _classify(correction.point_px, vertices)
        distortion_error = hypot(distorted_point[0] - ideal_point[0], distorted_point[1] - ideal_point[1])
        corrected_error = hypot(correction.point_px[0] - ideal_point[0], correction.point_px[1] - ideal_point[1])
        self.next_index = frame_index + 1
        return DistortionFrame(
            frame_index=frame_index,
            video_time_s=frame_index / self.config.fps,
            ideal_bgr=ideal_frame,
            distorted_bgr=distorted_frame,
            corrected_bgr=corrected_frame,
            ideal_point_px=ideal_point,
            distorted_point_px=distorted_point,
            correction=correction,
            ideal_status=ideal_status,
            baseline_status=baseline_status,
            corrected_status=corrected_status,
            distortion_error_px=distortion_error,
            corrected_error_px=corrected_error,
        )


def _classify(point: tuple[float, float], vertices: tuple[tuple[float, float], ...]) -> ZoneStatus:
    return ZoneStatus.INSIDE if point_in_polygon_inclusive(point, vertices) else ZoneStatus.OUTSIDE


def _csv_row(result: DistortionFrame, k1: float) -> dict[str, str | int]:
    return {
        "frame": result.frame_index,
        "video_time_s": f"{result.video_time_s:.3f}",
        "ideal_x_px": f"{result.ideal_point_px[0]:.6f}",
        "ideal_y_px": f"{result.ideal_point_px[1]:.6f}",
        "distorted_x_px": f"{result.distorted_point_px[0]:.6f}",
        "distorted_y_px": f"{result.distorted_point_px[1]:.6f}",
        "corrected_x_px": f"{result.correction.point_px[0]:.6f}",
        "corrected_y_px": f"{result.correction.point_px[1]:.6f}",
        "ideal_status": result.ideal_status.value,
        "baseline_status": result.baseline_status.value,
        "corrected_status": result.corrected_status.value,
        "distortion_error_px": f"{result.distortion_error_px:.6f}",
        "corrected_error_px": f"{result.corrected_error_px:.9f}",
        "reprojection_residual_px": f"{result.correction.reprojection_error_px:.9f}",
        "correction_iterations": result.correction.iterations,
        "k1": f"{k1:.6f}",
    }


def _first_outside(results: list[DistortionFrame], attribute: str) -> int | None:
    return next((item.frame_index for item in results if getattr(item, attribute) is ZoneStatus.OUTSIDE), None)


def export_distortion(
    replay: DistortionReplay,
    csv_path: str | Path = DEFAULT_CSV,
    png_path: str | Path | None = DEFAULT_PNG,
    evidence_path: str | Path | None = DEFAULT_EVIDENCE,
) -> list[DistortionFrame]:
    from minesafe.visualization.distortion_replay import DistortionReplayViewer

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (png_path, evidence_path):
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    results: list[DistortionFrame] = []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for frame_index in range(replay.config.frames):
            result = replay.process(frame_index)
            results.append(result)
            writer.writerow(_csv_row(result, replay.config.k1))

    visualizer = DistortionReplayViewer(replay.config, replay.camera)
    by_index = {item.frame_index: item for item in results}
    if png_path is not None:
        if 20 not in by_index:
            raise RuntimeError("Frame 20 is required for the Distortion comparison PNG")
        if not cv2.imwrite(str(png_path), visualizer.render(by_index[20], results)):
            raise RuntimeError(f"Could not write Distortion comparison PNG: {png_path}")
    if evidence_path is not None:
        evidence_frames = [by_index[index] for index in range(18, 23) if index in by_index]
        if len(evidence_frames) != 5:
            raise RuntimeError("Frames 18–22 are required for the Distortion exit evidence sheet")
        if not cv2.imwrite(str(evidence_path), visualizer.render_evidence_sheet(evidence_frames, results)):
            raise RuntimeError(f"Could not write Distortion evidence sheet: {evidence_path}")
    return results


def _report(results: list[DistortionFrame], replay: DistortionReplay, csv_path: Path, png_path: Path | None, evidence_path: Path | None) -> None:
    ideal_first = _first_outside(results, "ideal_status")
    baseline_first = _first_outside(results, "baseline_status")
    corrected_first = _first_outside(results, "corrected_status")
    baseline_disagreements = sum(item.ideal_status is not item.baseline_status for item in results)
    corrected_disagreements = sum(item.ideal_status is not item.corrected_status for item in results)
    max_correction_error = max(item.corrected_error_px for item in results)
    frame20 = next(item for item in results if item.frame_index == 20)
    print(f"Frames: {len(results)} at {replay.config.fps} fps; k1={replay.config.k1:.3f}")
    print(f"First OUTSIDE ideal/baseline/corrected: {ideal_first} / {baseline_first} / {corrected_first}")
    print(f"State disagreements with ideal baseline/corrected: {baseline_disagreements} / {corrected_disagreements} of {len(results)}")
    print(f"Maximum corrected trajectory error: {max_correction_error:.9f} px")
    print(f"Frame 20 ideal/distorted/corrected x: {frame20.ideal_point_px[0]:.3f} / {frame20.distorted_point_px[0]:.3f} / {frame20.correction.point_px[0]:.3f} px")
    print(f"Frame 20 statuses ideal/baseline/corrected: {frame20.ideal_status.value} / {frame20.baseline_status.value} / {frame20.corrected_status.value}")
    print(f"CSV: {csv_path}")
    if png_path is not None:
        print(f"PNG: {png_path}")
    if evidence_path is not None:
        print(f"Exit evidence: {evidence_path}")


def run_interactive(replay: DistortionReplay) -> int:
    from minesafe.visualization.distortion_replay import DistortionReplayViewer

    visualizer = DistortionReplayViewer(replay.config, replay.camera)
    window = "MineSafe Vision | Distortion radial lens distortion"
    paused = False
    current: DistortionFrame | None = None
    replay_results: list[DistortionFrame] = []
    while True:
        if not paused:
            if replay.next_index >= replay.config.frames:
                paused = True
            else:
                current = replay.process(replay.next_index)
                replay_results.append(current)
        if current is None:
            continue
        cv2.imshow(window, visualizer.render(current, replay_results))
        key = cv2.waitKey(0 if paused else max(1, round(1000 / replay.config.fps))) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in (ord("n"), ord(".")) and paused and replay.next_index < replay.config.frames:
            current = replay.process(replay.next_index)
            replay_results.append(current)
            paused = True
        elif key == ord("r"):
            replay.reset()
            visualizer = DistortionReplayViewer(replay.config, replay.camera)
            replay_results = []
            current = None
            paused = False
    cv2.destroyAllWindows()
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineSafe Vision Distortion: visualize and correct synthetic radial distortion")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Distortion YAML; reread on replay reset")
    parser.add_argument("--headless", action="store_true", help="export comparison PNGs and CSV without a window")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--skip-images", action="store_true", help="write only the CSV")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    replay = DistortionReplay(args.config)
    if not args.headless:
        return run_interactive(replay)
    png_path = None if args.skip_images else args.png
    evidence_path = None if args.skip_images else args.evidence
    results = export_distortion(replay, args.csv, png_path, evidence_path)
    _report(results, replay, args.csv, png_path, evidence_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
