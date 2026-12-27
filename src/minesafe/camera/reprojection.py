"""Synthetic camera reprojection measurements for a fixed calibration grid."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


TRUE_SCENE_K1 = -0.20
GRID_X_NORMALIZED = (-0.65, -0.40, -0.20, 0.0, 0.20, 0.40, 0.65)
GRID_Y_NORMALIZED = (-0.42, -0.22, 0.0, 0.22, 0.42)


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int = 640
    height: int = 360
    fx: float = 400.0
    fy: float = 400.0
    cx: float = 320.0
    cy: float = 180.0

    def matrix(self) -> np.ndarray:
        return np.asarray(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class CalibrationGrid:
    point_ids: tuple[str, ...]
    xyz_m: np.ndarray
    ideal_px: np.ndarray
    observed_px: np.ndarray


@dataclass(frozen=True)
class PanelMetrics:
    rmse_px: float
    p95_px: float
    errors_px: np.ndarray


@dataclass(frozen=True)
class ReprojectionResult:
    mode: str
    model_k1: float
    raw_prediction_px: np.ndarray
    ideal_prediction_px: np.ndarray
    raw_residual_px: np.ndarray
    ideal_residual_px: np.ndarray
    raw_metrics: PanelMetrics
    ideal_metrics: PanelMetrics


def make_calibration_grid(intrinsics: CameraIntrinsics) -> CalibrationGrid:
    """Create 35 deterministic landmarks; the scene distortion stays fixed."""
    ids: list[str] = []
    xyz: list[tuple[float, float, float]] = []
    ideal: list[tuple[float, float]] = []
    observed: list[tuple[float, float]] = []

    for row, y_normalized in enumerate(GRID_Y_NORMALIZED):
        for column, x_normalized in enumerate(GRID_X_NORMALIZED):
            point_id = f"grid_r{row:02d}_c{column:02d}"
            x_m = 2.0 * x_normalized
            y_m = 2.0 * y_normalized
            z_m = 2.0
            x = x_m / z_m
            y = y_m / z_m
            r2 = x * x + y * y
            radial_scale = 1.0 + TRUE_SCENE_K1 * r2
            ids.append(point_id)
            xyz.append((x_m, y_m, z_m))
            ideal.append((intrinsics.fx * x + intrinsics.cx, intrinsics.fy * y + intrinsics.cy))
            observed.append(
                (
                    intrinsics.fx * x * radial_scale + intrinsics.cx,
                    intrinsics.fy * y * radial_scale + intrinsics.cy,
                )
            )

    return CalibrationGrid(
        point_ids=tuple(ids),
        xyz_m=np.asarray(xyz, dtype=np.float64),
        ideal_px=np.asarray(ideal, dtype=np.float64),
        observed_px=np.asarray(observed, dtype=np.float64),
    )


def _metrics(residual_px: np.ndarray) -> PanelMetrics:
    errors = np.linalg.norm(residual_px, axis=1)
    return PanelMetrics(
        rmse_px=float(np.sqrt(np.mean(np.square(errors)))),
        p95_px=float(np.percentile(errors, 95)),
        errors_px=errors,
    )


def evaluate_reprojection(
    grid: CalibrationGrid,
    intrinsics: CameraIntrinsics,
    model_k1: float,
    mode: str,
) -> ReprojectionResult:
    """Measure raw projection and undistortion residuals in their own image frames."""
    camera_matrix = intrinsics.matrix()
    distortion = np.asarray([model_k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    raw_prediction, _ = cv2.projectPoints(grid.xyz_m, rvec, tvec, camera_matrix, distortion)
    raw_prediction_px = raw_prediction.reshape(-1, 2)
    ideal_prediction = cv2.undistortPoints(
        grid.observed_px.reshape(-1, 1, 2), camera_matrix, distortion, P=camera_matrix
    )
    ideal_prediction_px = ideal_prediction.reshape(-1, 2)
    raw_residual = raw_prediction_px - grid.observed_px
    ideal_residual = ideal_prediction_px - grid.ideal_px

    return ReprojectionResult(
        mode=mode,
        model_k1=float(model_k1),
        raw_prediction_px=raw_prediction_px,
        ideal_prediction_px=ideal_prediction_px,
        raw_residual_px=raw_residual,
        ideal_residual_px=ideal_residual,
        raw_metrics=_metrics(raw_residual),
        ideal_metrics=_metrics(ideal_residual),
    )


def evaluate_modes(
    grid: CalibrationGrid,
    intrinsics: CameraIntrinsics,
    configured_k1: float,
    challenge_k1: float,
) -> tuple[ReprojectionResult, ...]:
    """Return the pinhole baseline, configured model, and induced mismatch."""
    return (
        evaluate_reprojection(grid, intrinsics, 0.0, "A_PINHOLE"),
        evaluate_reprojection(grid, intrinsics, configured_k1, "B_CONFIGURED"),
        evaluate_reprojection(grid, intrinsics, challenge_k1, "C_MISMATCHED"),
    )
