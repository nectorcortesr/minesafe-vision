"""GroundProjection metric-ground replay: fixed scale versus image-to-ground homography."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
from dataclasses import dataclass
from math import hypot, sqrt
from pathlib import Path

import cv2
import yaml

from minesafe.replay.frame_source import SyntheticMineFrameSource
from minesafe.geometry.polygon import point_in_polygon_inclusive
from minesafe.geometry.homography import ImageToGroundHomography
from minesafe.domain.models import ZoneStatus


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "geometry" / "ground_projection.yaml"
DEFAULT_CSV = PROJECT_ROOT / "artifacts" / "geometry" / "ground_projection" / "per_frame_metrics.csv"
DEFAULT_DROPOUT_CSV = PROJECT_ROOT / "artifacts" / "geometry" / "ground_projection" / "missing_observation.csv"
DEFAULT_PNG = PROJECT_ROOT / "artifacts" / "geometry" / "ground_projection" / "frame_15_comparison.png"
CSV_FIELDS = (
    "frame",
    "video_time_s",
    "detection_present",
    "image_u_px",
    "image_v_px",
    "true_X_m",
    "true_Y_m",
    "homography_X_m",
    "homography_Y_m",
    "fixed_scale_X_m",
    "fixed_scale_Y_m",
    "reference_status",
    "homography_status",
    "fixed_scale_status",
    "homography_error_m",
    "fixed_scale_error_m",
)


@dataclass(frozen=True)
class GroundProjectionConfig:
    width: int
    height: int
    fps: int
    frames: int
    cx_px: float
    cy_px: float
    lateral_px_per_m: float
    depth_px_per_ratio: float
    depth_scale_m: float
    x_start_m: float
    x_step_m: float
    y_m: float
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    boundary_tolerance_m: float
    image_points_px: tuple[tuple[float, float], ...]
    ground_points_m: tuple[tuple[float, float], ...]
    validation_tolerance_m: float
    reserved_points_m: tuple[tuple[float, float], ...]
    missing_frame: int | None


@dataclass(frozen=True)
class GroundProjectionFrame:
    frame_index: int
    video_time_s: float
    camera_bgr: object
    detection_present: bool
    image_point_px: tuple[float, float]
    true_ground_m: tuple[float, float]
    homography_ground_m: tuple[float, float] | None
    fixed_scale_ground_m: tuple[float, float] | None
    reference_status: ZoneStatus
    homography_status: ZoneStatus
    fixed_scale_status: ZoneStatus
    homography_error_m: float | None
    fixed_scale_error_m: float | None


def load_ground_projection_config(path: str | Path, missing_frame_override: int | None = None) -> GroundProjectionConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    projection = data.get("projection", {})
    trajectory = data.get("trajectory", {})
    zone = data.get("zone", {})
    homography = data.get("homography", {})
    detection = data.get("detection", {})
    image_points = tuple((float(p[0]), float(p[1])) for p in homography.get("image_points_px", []))
    ground_points = tuple((float(p[0]), float(p[1])) for p in homography.get("ground_points_m", []))
    reserved = tuple((float(p[0]), float(p[1])) for p in homography.get("reserved_points_m", []))
    missing_frame = missing_frame_override
    if missing_frame is None:
        missing = detection.get("missing_frame")
        missing_frame = None if missing is None else int(missing)
    config = GroundProjectionConfig(
        width=int(replay.get("width", 640)),
        height=int(replay.get("height", 360)),
        fps=int(replay.get("fps", 20)),
        frames=int(replay.get("frames", 31)),
        cx_px=float(projection.get("cx_px", 320.0)),
        cy_px=float(projection.get("cy_px", 300.0)),
        lateral_px_per_m=float(projection.get("lateral_px_per_m", 100.0)),
        depth_px_per_ratio=float(projection.get("depth_px_per_ratio", 20.0)),
        depth_scale_m=float(projection.get("depth_scale_m", 10.0)),
        x_start_m=float(trajectory.get("x_start_m", -1.5)),
        x_step_m=float(trajectory.get("x_step_m", 0.1)),
        y_m=float(trajectory.get("y_m", 5.0)),
        x_min_m=float(zone.get("x_min_m", -0.5)),
        x_max_m=float(zone.get("x_max_m", 0.5)),
        y_min_m=float(zone.get("y_min_m", 4.0)),
        y_max_m=float(zone.get("y_max_m", 6.0)),
        boundary_tolerance_m=float(zone.get("boundary_tolerance_m", 1e-9)),
        image_points_px=image_points,
        ground_points_m=ground_points,
        validation_tolerance_m=float(homography.get("validation_tolerance_m", 0.01)),
        reserved_points_m=reserved,
        missing_frame=missing_frame,
    )
    if min(config.width, config.height, config.fps, config.frames) <= 0:
        raise ValueError("Replay dimensions, fps, and frame count must be positive")
    if len(config.image_points_px) < 4 or len(config.image_points_px) != len(config.ground_points_m):
        raise ValueError("homography requires at least four paired image and ground marks")
    return config


def ground_to_image(config: GroundProjectionConfig, point_m: tuple[float, float]) -> tuple[float, float]:
    """Apply the known synthetic plane-to-image projection."""
    x_m, y_m = point_m
    depth = 1.0 + y_m / config.depth_scale_m
    return (
        config.cx_px + config.lateral_px_per_m * x_m / depth,
        config.cy_px - config.depth_px_per_ratio * y_m / depth,
    )


def fixed_scale_image_to_ground(config: GroundProjectionConfig, point_px: tuple[float, float]) -> tuple[float, float]:
    """Intentionally simple baseline that ignores perspective depth."""
    u, v = point_px
    return (u - config.cx_px) / config.lateral_px_per_m, (config.cy_px - v) / config.depth_px_per_ratio


def ground_point_in_zone(point_m: tuple[float, float], config: GroundProjectionConfig) -> bool:
    x, y = point_m
    tolerance = config.boundary_tolerance_m
    return (
        config.x_min_m - tolerance <= x <= config.x_max_m + tolerance
        and config.y_min_m - tolerance <= y <= config.y_max_m + tolerance
    )


class GroundProjectionReplay:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, missing_frame_override: int | None = None) -> None:
        self.config_path = Path(config_path)
        self.missing_frame_override = missing_frame_override
        self.reset()

    def reset(self) -> None:
        self.config = load_ground_projection_config(self.config_path, self.missing_frame_override)
        self.homography = ImageToGroundHomography.fit(self.config.image_points_px, self.config.ground_points_m)
        self.source = SyntheticMineFrameSource(self.config.width, self.config.height)
        self.next_index = 0

    def process(self, frame_index: int) -> GroundProjectionFrame:
        true_ground = (self.config.x_start_m + self.config.x_step_m * frame_index, self.config.y_m)
        ideal_image_point = ground_to_image(self.config, true_ground)
        camera_frame = self.source.read(
            frame_index,
            pedestrian_footpoint_px=(int(round(ideal_image_point[0])), int(round(ideal_image_point[1]))),
        )
        detected = frame_index != self.config.missing_frame
        reference_status = ZoneStatus.INSIDE if ground_point_in_zone(true_ground, self.config) else ZoneStatus.OUTSIDE
        if detected:
            homography_ground = self.homography.image_to_ground(ideal_image_point)
            fixed_ground = fixed_scale_image_to_ground(self.config, ideal_image_point)
            homography_status = ZoneStatus.INSIDE if ground_point_in_zone(homography_ground, self.config) else ZoneStatus.OUTSIDE
            fixed_status = ZoneStatus.INSIDE if ground_point_in_zone(fixed_ground, self.config) else ZoneStatus.OUTSIDE
            homography_error = hypot(homography_ground[0] - true_ground[0], homography_ground[1] - true_ground[1])
            fixed_error = hypot(fixed_ground[0] - true_ground[0], fixed_ground[1] - true_ground[1])
        else:
            homography_ground = None
            fixed_ground = None
            homography_status = ZoneStatus.UNKNOWN
            fixed_status = ZoneStatus.UNKNOWN
            homography_error = None
            fixed_error = None
        self.next_index = frame_index + 1
        return GroundProjectionFrame(
            frame_index=frame_index,
            video_time_s=frame_index / self.config.fps,
            camera_bgr=camera_frame,
            detection_present=detected,
            image_point_px=ideal_image_point,
            true_ground_m=true_ground,
            homography_ground_m=homography_ground,
            fixed_scale_ground_m=fixed_ground,
            reference_status=reference_status,
            homography_status=homography_status,
            fixed_scale_status=fixed_status,
            homography_error_m=homography_error,
            fixed_scale_error_m=fixed_error,
        )


def _csv_row(result: GroundProjectionFrame) -> dict[str, str | int]:
    def value(point: tuple[float, float] | None, axis: int) -> str:
        return "" if point is None else f"{point[axis]:.9f}"

    return {
        "frame": result.frame_index,
        "video_time_s": f"{result.video_time_s:.3f}",
        "detection_present": str(result.detection_present).lower(),
        "image_u_px": f"{result.image_point_px[0]:.6f}" if result.detection_present else "",
        "image_v_px": f"{result.image_point_px[1]:.6f}" if result.detection_present else "",
        "true_X_m": f"{result.true_ground_m[0]:.6f}",
        "true_Y_m": f"{result.true_ground_m[1]:.6f}",
        "homography_X_m": value(result.homography_ground_m, 0),
        "homography_Y_m": value(result.homography_ground_m, 1),
        "fixed_scale_X_m": value(result.fixed_scale_ground_m, 0),
        "fixed_scale_Y_m": value(result.fixed_scale_ground_m, 1),
        "reference_status": result.reference_status.value,
        "homography_status": result.homography_status.value,
        "fixed_scale_status": result.fixed_scale_status.value,
        "homography_error_m": "" if result.homography_error_m is None else f"{result.homography_error_m:.12f}",
        "fixed_scale_error_m": "" if result.fixed_scale_error_m is None else f"{result.fixed_scale_error_m:.9f}",
    }


def _rmse(results: list[GroundProjectionFrame], field: str) -> float:
    errors = [getattr(item, field) for item in results if getattr(item, field) is not None]
    return sqrt(sum(error * error for error in errors) / len(errors)) if errors else float("nan")


def _first_inside(results: list[GroundProjectionFrame], field: str) -> int | None:
    return next((item.frame_index for item in results if getattr(item, field) is ZoneStatus.INSIDE), None)


def export_ground_projection(
    replay: GroundProjectionReplay,
    csv_path: str | Path = DEFAULT_CSV,
    png_path: str | Path | None = DEFAULT_PNG,
) -> list[GroundProjectionFrame]:
    from minesafe.visualization.ground_projection import GroundProjectionViewer

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path is not None:
        png_path = Path(png_path)
        png_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[GroundProjectionFrame] = []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for frame_index in range(replay.config.frames):
            result = replay.process(frame_index)
            results.append(result)
            writer.writerow(_csv_row(result))
    if png_path is not None:
        png_frame = next((item for item in results if item.frame_index == 15), results[-1])
        image = GroundProjectionViewer(replay.config).render(png_frame, results)
        if not cv2.imwrite(str(png_path), image):
            raise RuntimeError(f"Could not write GroundProjection comparison PNG: {png_path}")
    return results


def _report(results: list[GroundProjectionFrame], replay: GroundProjectionReplay, csv_path: Path, png_path: Path | None) -> None:
    missing = sum(not item.detection_present for item in results)
    print(f"Frames: {len(results)} at {replay.config.fps} fps; missing detections: {missing}")
    print(f"RMSE fixed scale / homography: {_rmse(results, 'fixed_scale_error_m'):.6f} / {_rmse(results, 'homography_error_m'):.9f} m")
    print(f"First INSIDE reference / homography / fixed scale: {_first_inside(results, 'reference_status')} / {_first_inside(results, 'homography_status')} / {_first_inside(results, 'fixed_scale_status')}")
    for reserved_ground in replay.config.reserved_points_m:
        reserved_pixel = ground_to_image(replay.config, reserved_ground)
        reserved_h = replay.homography.image_to_ground(reserved_pixel)
        reserved_fixed = fixed_scale_image_to_ground(replay.config, reserved_pixel)
        homography_reserved_error = hypot(reserved_h[0] - reserved_ground[0], reserved_h[1] - reserved_ground[1])
        print(
            f"Reserved ({reserved_ground[0]:g},{reserved_ground[1]:g}) m -> "
            f"H ({reserved_h[0]:.6f}, {reserved_h[1]:.6f}) m, error {homography_reserved_error:.9f} m "
            f"(tolerance {replay.config.validation_tolerance_m:.3f} m); "
            f"fixed ({reserved_fixed[0]:.6f}, {reserved_fixed[1]:.6f}) m"
        )
    if replay.config.missing_frame is not None:
        missing_item = next((item for item in results if item.frame_index == replay.config.missing_frame), None)
        if missing_item:
            print(f"Frame {missing_item.frame_index} ({missing_item.video_time_s:.2f}s) without detection: H={missing_item.homography_status.value}, fixed={missing_item.fixed_scale_status.value}; excluded from RMSE")
    print(f"CSV: {csv_path}")
    if png_path is not None:
        print(f"PNG: {png_path}")


def run_interactive(replay: GroundProjectionReplay) -> int:
    from minesafe.visualization.ground_projection import GroundProjectionViewer

    visualizer = GroundProjectionViewer(replay.config)
    title = "MineSafe Vision | GroundProjection image to metric ground"
    paused = False
    current: GroundProjectionFrame | None = None
    history: list[GroundProjectionFrame] = []
    while True:
        if not paused:
            if replay.next_index >= replay.config.frames:
                paused = True
            else:
                current = replay.process(replay.next_index)
                history.append(current)
        if current is None:
            continue
        cv2.imshow(title, visualizer.render(current, history))
        key = cv2.waitKey(0 if paused else max(1, round(1000 / replay.config.fps))) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in (ord("n"), ord(".")) and paused and replay.next_index < replay.config.frames:
            current = replay.process(replay.next_index)
            history.append(current)
            paused = True
        elif key == ord("r"):
            replay.reset()
            visualizer = GroundProjectionViewer(replay.config)
            history = []
            current = None
            paused = False
    cv2.destroyAllWindows()
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineSafe Vision GroundProjection: metric ground-plane homography")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="GroundProjection YAML, reread on replay reset")
    parser.add_argument("--headless", action="store_true", help="write comparison PNG/CSV without a window")
    parser.add_argument("--missing-frame", type=int, default=None, help="omit detection on this frame")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--skip-png", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    replay = GroundProjectionReplay(args.config, missing_frame_override=args.missing_frame)
    if not args.headless:
        return run_interactive(replay)
    png_path = None if args.skip_png else args.png
    results = export_ground_projection(replay, args.csv, png_path)
    _report(results, replay, args.csv, png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
