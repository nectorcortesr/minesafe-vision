"""Camera reprojection viewer and publication-ready evidence rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from minesafe.camera.reprojection import (
    CalibrationGrid,
    CameraIntrinsics,
    ReprojectionResult,
    evaluate_modes,
    evaluate_reprojection,
    make_calibration_grid,
)


BACKGROUND = (246, 247, 244)
INK = (36, 48, 57)
MUTED = (93, 105, 112)
GRID = (210, 218, 220)
OBSERVED = (18, 117, 194)
PREDICTION = (45, 150, 75)
RESIDUAL = (30, 91, 222)


def _draw_grid(image: np.ndarray, points: np.ndarray) -> None:
    rows, columns = 5, 7
    for row in range(rows):
        row_points = points[row * columns : (row + 1) * columns]
        for start, end in zip(row_points[:-1], row_points[1:]):
            cv2.line(image, _pixel(start), _pixel(end), GRID, 1, cv2.LINE_AA)
    for column in range(columns):
        column_points = points[column::columns]
        for start, end in zip(column_points[:-1], column_points[1:]):
            cv2.line(image, _pixel(start), _pixel(end), GRID, 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), (165, 176, 180), 1)


def _pixel(point: np.ndarray | tuple[float, float]) -> tuple[int, int]:
    return int(round(float(point[0]))), int(round(float(point[1])))


def _draw_correspondences(
    image: np.ndarray,
    reference: np.ndarray,
    prediction: np.ndarray,
    point_ids: tuple[str, ...],
) -> None:
    for point_id, ref, pred in zip(point_ids, reference, prediction):
        ref_xy = _pixel(ref)
        pred_xy = _pixel(pred)
        if np.linalg.norm(pred - ref) > 0.25:
            cv2.arrowedLine(image, ref_xy, pred_xy, RESIDUAL, 1, cv2.LINE_AA, tipLength=0.28)
        cv2.circle(image, ref_xy, 4, OBSERVED, -1, cv2.LINE_AA)
        cv2.drawMarker(image, pred_xy, PREDICTION, cv2.MARKER_CROSS, 9, 2, cv2.LINE_AA)
        cv2.putText(image, point_id[-5:], (ref_xy[0] + 5, ref_xy[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.24, MUTED, 1, cv2.LINE_AA)


def render_comparison_row(
    grid: CalibrationGrid,
    result: ReprojectionResult,
    intrinsics: CameraIntrinsics,
    sample_id: str = "fixed_35_point_grid_v1",
) -> np.ndarray:
    """Render raw and undistorted comparisons side by side for one model."""
    header, footer = 86, 62
    canvas = np.full((header + intrinsics.height + footer, intrinsics.width * 2, 3), (34, 43, 49), dtype=np.uint8)
    for panel_index, (title, reference, prediction, metrics) in enumerate(
        (
            ("RAW DISTORTED IMAGE", grid.observed_px, result.raw_prediction_px, result.raw_metrics),
            ("CORRECTED IDEAL IMAGE", grid.ideal_px, result.ideal_prediction_px, result.ideal_metrics),
        )
    ):
        x0 = panel_index * intrinsics.width
        cv2.putText(canvas, title, (x0 + 18, 57), cv2.FONT_HERSHEY_DUPLEX, 0.62, (235, 240, 238), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"N=35  |  RMSE {metrics.rmse_px:.3f} px  |  P95 {metrics.p95_px:.3f} px", (x0 + 18, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 201, 211), 1, cv2.LINE_AA)
        image = np.full((intrinsics.height, intrinsics.width, 3), BACKGROUND, dtype=np.uint8)
        _draw_grid(image, reference)
        _draw_correspondences(image, reference, prediction, grid.point_ids)
        canvas[header : header + intrinsics.height, x0 : x0 + intrinsics.width] = image
        legend_y = header + intrinsics.height + 22
        cv2.circle(canvas, (x0 + 20, legend_y - 4), 5, OBSERVED, -1, cv2.LINE_AA)
        cv2.putText(canvas, "reference", (x0 + 31, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (224, 231, 230), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (x0 + 127, legend_y - 4), PREDICTION, cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)
        cv2.putText(canvas, "model", (x0 + 139, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (224, 231, 230), 1, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (x0 + 209, legend_y - 4), (x0 + 238, legend_y - 4), RESIDUAL, 1, cv2.LINE_AA, tipLength=0.3)
        cv2.putText(canvas, "residual", (x0 + 246, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (224, 231, 230), 1, cv2.LINE_AA)

    mode_label = result.mode.replace("_", " ")
    cv2.putText(canvas, f"SIMULATION  |  {sample_id}  |  {mode_label}  |  MODEL k1={result.model_k1:+.2f}", (18, 18), cv2.FONT_HERSHEY_DUPLEX, 0.51, (246, 248, 243), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Image coordinates: origin top-left; u right; v down. Residual arrows use the panel's own pixel frame.", (18, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (179, 194, 198), 1, cv2.LINE_AA)
    return canvas


def render_comparison_sheet(
    grid: CalibrationGrid,
    results: tuple[ReprojectionResult, ...],
    intrinsics: CameraIntrinsics,
    sample_id: str = "fixed_35_point_grid_v1",
) -> np.ndarray:
    rows = [render_comparison_row(grid, result, intrinsics, sample_id) for result in results]
    gap = np.full((16, intrinsics.width * 2, 3), (226, 230, 228), dtype=np.uint8)
    sheet_parts: list[np.ndarray] = []
    for index, row in enumerate(rows):
        if index:
            sheet_parts.append(gap)
        sheet_parts.append(row)
    return np.vstack(sheet_parts)


class CalibrationViewer:
    """Static calibration sample viewer with A/B/C selection and YAML reload."""

    def __init__(self, config_path: str | Path, config: object) -> None:
        self.config_path = Path(config_path)
        self.config = config
        self.grid = make_calibration_grid(config.intrinsics)
        self.mode = "B_CONFIGURED"
        self.error_message: str | None = None

    def _result(self, mode: str) -> ReprojectionResult:
        mode_k1 = {
            "A_PINHOLE": 0.0,
            "B_CONFIGURED": self.config.model_k1,
            "C_MISMATCHED": self.config.challenge_k1,
        }[mode]
        return evaluate_reprojection(self.grid, self.config.intrinsics, mode_k1, mode)

    def set_mode(self, mode: str) -> None:
        if mode not in {"A_PINHOLE", "B_CONFIGURED", "C_MISMATCHED"}:
            raise ValueError(f"Unsupported camera diagnostic mode: {mode}")
        self.mode = mode

    def render_current(self) -> np.ndarray:
        result = self._result(self.mode)
        canvas = render_comparison_row(self.grid, result, self.config.intrinsics, self.config.sample_id)
        if self.error_message:
            cv2.rectangle(canvas, (0, canvas.shape[0] - 32), (canvas.shape[1] - 1, canvas.shape[0] - 1), (34, 43, 49), -1)
            cv2.putText(canvas, f"CONFIG ERROR: {self.error_message[:150]}", (12, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 90, 235), 1, cv2.LINE_AA)
        return canvas

    def reload(self) -> None:
        self._reload()

    def _reload(self) -> None:
        try:
            with self.config_path.open("r", encoding="utf-8") as handle:
                document = yaml.safe_load(handle) or {}
            camera = document.get("camera", {})
            image = document.get("image", {})
            model = document.get("model", {})
            evaluation = document.get("evaluation", {})
            intrinsics = CameraIntrinsics(
                width=int(image.get("width", 640)), height=int(image.get("height", 360)),
                fx=float(camera.get("fx_px", 400)), fy=float(camera.get("fy_px", 400)),
                cx=float(camera.get("cx_px", 320)), cy=float(camera.get("cy_px", 180)),
            )
            if (intrinsics.width, intrinsics.height) != (640, 360):
                raise ValueError("The fixed sample requires 640 x 360")
            configured_k1 = float(model.get("k1", -0.20))
            challenge_k1 = float(evaluation.get("challenge_k1", -0.10))
            if min(intrinsics.fx, intrinsics.fy) <= 0 or not np.isfinite(
                [intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy, configured_k1, challenge_k1]
            ).all():
                raise ValueError("Camera parameters and model coefficients must be finite; focal lengths must be positive")
            if not (0 <= intrinsics.cx < intrinsics.width and 0 <= intrinsics.cy < intrinsics.height):
                raise ValueError("Principal point must lie inside the configured image")
            refreshed = type(self.config)(
                intrinsics=intrinsics,
                model_k1=configured_k1,
                challenge_k1=challenge_k1,
                sample_id=str(document.get("sample", {}).get("id", self.config.sample_id)),
            )
            refreshed_grid = make_calibration_grid(intrinsics)
            self.config = refreshed
            self.grid = refreshed_grid
            self.error_message = None
        except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
            self.error_message = str(error)

    def run(self) -> None:
        window = "MineSafe Vision | Camera Reprojection Diagnostic"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1450, 650)
        key_to_mode = {ord("a"): "A_PINHOLE", ord("b"): "B_CONFIGURED", ord("c"): "C_MISMATCHED"}
        while True:
            canvas = self.render_current()
            cv2.putText(canvas, "HOLD  |  A: pinhole  B: configured model  C: mismatch  R: reload YAML  Q: close", (18, canvas.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (228, 237, 235), 1, cv2.LINE_AA)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in key_to_mode:
                self.set_mode(key_to_mode[key])
            elif key in (ord("r"), ord("R")):
                self.reload()
        cv2.destroyWindow(window)
