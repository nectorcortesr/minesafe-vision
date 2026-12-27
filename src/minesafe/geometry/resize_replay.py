"""Resize replay processing and headless coordinate-transform comparison."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml

from minesafe.geometry.polygon import evaluate_detection, point_in_polygon_inclusive
from minesafe.domain.models import Detection, ZoneStatus
from minesafe.replay.pipeline import ReplaySession
from minesafe.geometry.image_transform import LetterboxTransform


DEFAULT_BASE_CONFIG = PROJECT_ROOT / "configs" / "replay" / "synthetic_demo.yaml"
DEFAULT_RESIZE_CONFIG = PROJECT_ROOT / "configs" / "geometry" / "resize_diagnostic.yaml"
DEFAULT_CSV = PROJECT_ROOT / "artifacts" / "geometry" / "resize" / "per_frame_metrics.csv"
DEFAULT_PNG = PROJECT_ROOT / "artifacts" / "geometry" / "resize" / "frame_20_comparison.png"
CSV_FIELDS = (
    "frame",
    "video_time_s",
    "source_x_px",
    "source_y_px",
    "letterboxed_x_px",
    "letterboxed_y_px",
    "reference_status",
    "corrected_status",
    "defective_status",
    "scale",
    "offset_x_px",
    "offset_y_px",
)


@dataclass(frozen=True)
class ComparisonFrame:
    frame_index: int
    video_time_s: float
    frame_bgr: np.ndarray
    detection: Detection | None
    reference_status: ZoneStatus
    corrected_status: ZoneStatus
    defective_status: ZoneStatus
    transformed_footpoint_px: tuple[float, float] | None


class ResizeReplay:
    """Reuse synthetic scene replay's deterministic source/detector while comparing coordinate frames."""

    def __init__(
        self,
        base_config_path: str | Path = DEFAULT_BASE_CONFIG,
        resize_config_path: str | Path = DEFAULT_RESIZE_CONFIG,
        missing_frame: int | None = None,
        canvas_size_override: tuple[int, int] | None = None,
    ) -> None:
        self.base_config_path = Path(base_config_path)
        self.resize_config_path = Path(resize_config_path)
        self.missing_frame = missing_frame
        self.canvas_size_override = canvas_size_override
        self.session = ReplaySession(self.base_config_path, missing_frame_override=missing_frame)
        self.reset()

    def reset(self) -> None:
        self.session.reset()
        canvas_size = self.canvas_size_override or self._load_canvas_size()
        self.transform = LetterboxTransform.fit(
            (self.session.config.width, self.session.config.height),
            canvas_size,
        )
        self.next_index = 0

    def _load_canvas_size(self) -> tuple[int, int]:
        with self.resize_config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        canvas = data.get("canvas", {})
        return int(canvas.get("width", 320)), int(canvas.get("height", 240))

    def process(self, frame_index: int) -> ComparisonFrame:
        frame = self.session.source.read(frame_index)
        detection = self.session.detector.detect(frame_index)
        vertices = self.session.vertices_px
        reference_status = evaluate_detection(detection, vertices)
        transformed_point: tuple[float, float] | None = None
        if detection is None:
            corrected_status = ZoneStatus.UNKNOWN
            defective_status = ZoneStatus.UNKNOWN
        else:
            transformed_point = self.transform.forward_point(detection.footpoint_px)
            transformed_vertices = self.transform.forward_polygon(vertices)
            corrected_status = (
                ZoneStatus.INSIDE
                if point_in_polygon_inclusive(transformed_point, transformed_vertices)
                else ZoneStatus.OUTSIDE
            )
            # Intentional failure: point is transformed but polygon stays native.
            defective_status = (
                ZoneStatus.INSIDE
                if point_in_polygon_inclusive(transformed_point, vertices)
                else ZoneStatus.OUTSIDE
            )
        self.next_index = frame_index + 1
        return ComparisonFrame(
            frame_index=frame_index,
            video_time_s=frame_index / self.session.config.fps,
            frame_bgr=frame,
            detection=detection,
            reference_status=reference_status,
            corrected_status=corrected_status,
            defective_status=defective_status,
            transformed_footpoint_px=transformed_point,
        )


def _csv_row(result: ComparisonFrame, transform: LetterboxTransform) -> dict[str, str | int]:
    detection = result.detection
    point = result.transformed_footpoint_px
    return {
        "frame": result.frame_index,
        "video_time_s": f"{result.video_time_s:.3f}",
        "source_x_px": "" if detection is None else detection.footpoint_px[0],
        "source_y_px": "" if detection is None else detection.footpoint_px[1],
        "letterboxed_x_px": "" if point is None else f"{point[0]:.3f}",
        "letterboxed_y_px": "" if point is None else f"{point[1]:.3f}",
        "reference_status": result.reference_status.value,
        "corrected_status": result.corrected_status.value,
        "defective_status": result.defective_status.value,
        "scale": f"{transform.scale:.6f}",
        "offset_x_px": f"{transform.offset_x:.3f}",
        "offset_y_px": f"{transform.offset_y:.3f}",
    }


def _first_inside(results: list[ComparisonFrame], field: str) -> int | None:
    return next((item.frame_index for item in results if getattr(item, field) is ZoneStatus.INSIDE), None)


def export_comparison(
    replay: ResizeReplay,
    csv_path: str | Path = DEFAULT_CSV,
    png_path: str | Path | None = DEFAULT_PNG,
) -> list[ComparisonFrame]:
    from minesafe.visualization.resize_comparison import ResizeComparisonViewer

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path is not None:
        png_path = Path(png_path)
        png_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[ComparisonFrame] = []
    frame20: ComparisonFrame | None = None
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for frame_index in range(replay.session.config.frames):
            result = replay.process(frame_index)
            results.append(result)
            writer.writerow(_csv_row(result, replay.transform))
            if frame_index == 20:
                frame20 = result

    if png_path is not None:
        if frame20 is None:
            raise RuntimeError("The replay did not contain frame 20 for the comparison PNG")
        visualizer = ResizeComparisonViewer(replay.session.config, replay.transform)
        comparison = visualizer.render_triptych(frame20)
        if not cv2.imwrite(str(png_path), comparison):
            raise RuntimeError(f"Could not write comparison PNG to {png_path}")
    return results


def _report(results: list[ComparisonFrame], replay: ResizeReplay, csv_path: Path, png_path: Path | None) -> None:
    reference_matches = sum(item.reference_status is item.corrected_status for item in results)
    defective_matches = sum(item.reference_status is item.defective_status for item in results)
    print(f"Frames: {len(results)} at {replay.session.config.fps} fps")
    print(f"Canvas: {replay.transform.canvas_width}x{replay.transform.canvas_height}")
    print(f"Letterbox: scale={replay.transform.scale:.6f}, offset=({replay.transform.offset_x:.3f}, {replay.transform.offset_y:.3f}) px")
    print(f"Reference/corrected matches: {reference_matches}/{len(results)}")
    print(f"Reference/defective matches: {defective_matches}/{len(results)}")
    print(f"First INSIDE reference/corrected/defective: {_first_inside(results, 'reference_status')} / {_first_inside(results, 'corrected_status')} / {_first_inside(results, 'defective_status')}")
    if replay.missing_frame is not None:
        result = next((item for item in results if item.frame_index == replay.missing_frame), None)
        states = "outside replay" if result is None else f"{result.reference_status.value} / {result.corrected_status.value} / {result.defective_status.value}"
        print(f"Missing frame {replay.missing_frame} states (reference/corrected/defective): {states}")
    print(f"CSV: {csv_path}")
    if png_path is not None:
        print(f"PNG: {png_path}")


def run_interactive(replay: ResizeReplay) -> int:
    from minesafe.visualization.resize_comparison import ResizeComparisonViewer

    visualizer = ResizeComparisonViewer(replay.session.config, replay.transform)
    title = "MineSafe Vision | Resize coordinate frames"
    paused = False
    fault_enabled = False
    current: ComparisonFrame | None = None
    while True:
        if not paused:
            if replay.next_index >= replay.session.config.frames:
                paused = True
            else:
                current = replay.process(replay.next_index)
        if current is None:
            continue
        cv2.imshow(title, visualizer.render_pair(current, fault_enabled=fault_enabled))
        delay = 0 if paused else max(1, round(1000 / replay.session.config.fps))
        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in (ord("n"), ord(".")) and paused:
            next_index = min(replay.next_index, replay.session.config.frames - 1)
            current = replay.process(next_index)
            paused = True
        elif key in (ord("f"), ord("F")):
            # Re-render the cached frame only; no replay time advances.
            fault_enabled = not fault_enabled
        elif key == ord("r"):
            replay.reset()
            visualizer = ResizeComparisonViewer(replay.session.config, replay.transform)
            paused = False
            fault_enabled = False
            current = None
    cv2.destroyAllWindows()
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineSafe Vision Resize: compare native and letterboxed coordinates")
    parser.add_argument("--headless", action="store_true", help="export a CSV/PNG comparison without a window")
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--config", type=Path, default=DEFAULT_RESIZE_CONFIG, help="Resize canvas config")
    parser.add_argument("--missing-frame", type=int, default=None, help="omit detection on this frame")
    parser.add_argument("--canvas-width", type=int, default=None, help="override configured canvas width")
    parser.add_argument("--canvas-height", type=int, default=None, help="override configured canvas height")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="comparison CSV path")
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG, help="frame 20 comparison PNG path")
    parser.add_argument("--skip-png", action="store_true", help="do not write the PNG (useful for dropout runs)")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if (args.canvas_width is None) != (args.canvas_height is None):
        raise SystemExit("--canvas-width and --canvas-height must be supplied together")
    size_override = None if args.canvas_width is None else (args.canvas_width, args.canvas_height)
    replay = ResizeReplay(
        base_config_path=args.base_config,
        resize_config_path=args.config,
        missing_frame=args.missing_frame,
        canvas_size_override=size_override,
    )
    if not args.headless:
        return run_interactive(replay)
    png_path = None if args.skip_png else args.png
    results = export_comparison(replay, csv_path=args.csv, png_path=png_path)
    _report(results, replay, args.csv, png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
