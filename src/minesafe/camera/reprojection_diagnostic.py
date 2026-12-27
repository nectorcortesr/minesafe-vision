"""Configuration, CSV evidence, and command-line entry point for camera diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from minesafe.camera.reprojection import (
    CameraIntrinsics,
    ReprojectionResult,
    TRUE_SCENE_K1,
    evaluate_modes,
    make_calibration_grid,
)
from minesafe.paths import PROJECT_ROOT
from minesafe.visualization.camera_reprojection import CalibrationViewer, render_comparison_sheet


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "camera" / "reprojection.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "camera" / "reprojection"


@dataclass(frozen=True)
class DiagnosticConfig:
    intrinsics: CameraIntrinsics
    model_k1: float
    challenge_k1: float
    sample_id: str


def load_diagnostic_config(path: str | Path = DEFAULT_CONFIG) -> DiagnosticConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        document: dict[str, Any] = yaml.safe_load(handle) or {}
    image = document.get("image", {})
    camera = document.get("camera", {})
    model = document.get("model", {})
    evaluation = document.get("evaluation", {})
    intrinsics = CameraIntrinsics(
        width=int(image.get("width", 640)),
        height=int(image.get("height", 360)),
        fx=float(camera.get("fx_px", 400.0)),
        fy=float(camera.get("fy_px", 400.0)),
        cx=float(camera.get("cx_px", 320.0)),
        cy=float(camera.get("cy_px", 180.0)),
    )
    result = DiagnosticConfig(
        intrinsics=intrinsics,
        model_k1=float(model.get("k1", -0.20)),
        challenge_k1=float(evaluation.get("challenge_k1", -0.10)),
        sample_id=str(document.get("sample", {}).get("id", "fixed_35_point_grid_v1")),
    )
    values = (intrinsics.fx, intrinsics.fy, result.model_k1, result.challenge_k1)
    if min(intrinsics.width, intrinsics.height, intrinsics.fx, intrinsics.fy) <= 0:
        raise ValueError("Image dimensions and focal lengths must be positive")
    if not np.isfinite(values).all() or not np.isfinite([intrinsics.cx, intrinsics.cy]).all():
        raise ValueError("Camera parameters must be finite")
    if not (0 <= intrinsics.cx < intrinsics.width and 0 <= intrinsics.cy < intrinsics.height):
        raise ValueError("Principal point must lie inside the configured image")
    if (intrinsics.width, intrinsics.height) != (640, 360):
        raise ValueError("The fixed synthetic calibration sample is defined at 640 x 360")
    return result


def _result_by_mode(results: tuple[ReprojectionResult, ...], mode: str) -> ReprojectionResult:
    return next(result for result in results if result.mode == mode)


def write_residual_csv(path: Path, grid: Any, results: tuple[ReprojectionResult, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "point_id",
        "mode",
        "model_k1",
        "X_m",
        "Y_m",
        "Z_m",
        "ideal_reference_u_px",
        "ideal_reference_v_px",
        "raw_observation_u_px",
        "raw_observation_v_px",
        "raw_prediction_u_px",
        "raw_prediction_v_px",
        "raw_residual_u_px",
        "raw_residual_v_px",
        "raw_error_px",
        "ideal_prediction_u_px",
        "ideal_prediction_v_px",
        "ideal_residual_u_px",
        "ideal_residual_v_px",
        "ideal_error_px",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for index, point_id in enumerate(grid.point_ids):
                xyz = grid.xyz_m[index]
                ideal = grid.ideal_px[index]
                observed = grid.observed_px[index]
                raw_prediction = result.raw_prediction_px[index]
                ideal_prediction = result.ideal_prediction_px[index]
                raw_residual = result.raw_residual_px[index]
                ideal_residual = result.ideal_residual_px[index]
                writer.writerow(
                    {
                        "point_id": point_id,
                        "mode": result.mode,
                        "model_k1": f"{result.model_k1:.6f}",
                        "X_m": f"{xyz[0]:.6f}",
                        "Y_m": f"{xyz[1]:.6f}",
                        "Z_m": f"{xyz[2]:.6f}",
                        "ideal_reference_u_px": f"{ideal[0]:.6f}",
                        "ideal_reference_v_px": f"{ideal[1]:.6f}",
                        "raw_observation_u_px": f"{observed[0]:.6f}",
                        "raw_observation_v_px": f"{observed[1]:.6f}",
                        "raw_prediction_u_px": f"{raw_prediction[0]:.6f}",
                        "raw_prediction_v_px": f"{raw_prediction[1]:.6f}",
                        "raw_residual_u_px": f"{raw_residual[0]:.6f}",
                        "raw_residual_v_px": f"{raw_residual[1]:.6f}",
                        "raw_error_px": f"{result.raw_metrics.errors_px[index]:.6f}",
                        "ideal_prediction_u_px": f"{ideal_prediction[0]:.6f}",
                        "ideal_prediction_v_px": f"{ideal_prediction[1]:.6f}",
                        "ideal_residual_u_px": f"{ideal_residual[0]:.6f}",
                        "ideal_residual_v_px": f"{ideal_residual[1]:.6f}",
                        "ideal_error_px": f"{result.ideal_metrics.errors_px[index]:.6f}",
                    }
                )


def export_diagnostic(
    config: DiagnosticConfig,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    commands: list[str] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grid = make_calibration_grid(config.intrinsics)
    results = evaluate_modes(grid, config.intrinsics, config.model_k1, config.challenge_k1)
    image_path = output / "camera_reprojection_comparison.png"
    csv_path = output / "point_reprojection_residuals.csv"
    metadata_path = output / "run_metadata.json"
    image = render_comparison_sheet(grid, results, config.intrinsics)
    if not cv2.imwrite(str(image_path), image):
        raise OSError(f"Could not write comparison image: {image_path}")
    write_residual_csv(csv_path, grid, results)
    metadata = {
        "sample_id": config.sample_id,
        "source": "Deterministic synthetic XYZ grid; ideal and distorted pixels generated analytically; no real camera or dataset.",
        "image_size_px": [config.intrinsics.width, config.intrinsics.height],
        "camera_matrix": config.intrinsics.matrix().tolist(),
        "distortion_coefficients_order": ["k1", "k2", "p1", "p2", "k3"],
        "true_scene_coefficients": [TRUE_SCENE_K1, 0.0, 0.0, 0.0, 0.0],
        "configured_model_k1": config.model_k1,
        "challenge_model_k1": config.challenge_k1,
        "rotation_vector": [0.0, 0.0, 0.0],
        "translation_vector": [0.0, 0.0, 0.0],
        "point_count": len(grid.point_ids),
        "metrics_definition": "Per-point Euclidean residual in the named image frame; RMSE=sqrt(mean(error_px^2)); p95=numpy.percentile(error_px,95).",
        "opencv_version": cv2.__version__,
        "commands": commands or [],
        "outputs": {
            "comparison_png": image_path.name,
            "residual_csv": csv_path.name,
        },
        "results": {
            result.mode: {
                "model_k1": result.model_k1,
                "raw_distorted_image_px": {
                    "rmse_px": result.raw_metrics.rmse_px,
                    "p95_px": result.raw_metrics.p95_px,
                },
                "corrected_ideal_image_px": {
                    "rmse_px": result.ideal_metrics.rmse_px,
                    "p95_px": result.ideal_metrics.p95_px,
                },
            }
            for result in results
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"image": image_path, "csv": csv_path, "metadata": metadata_path, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect camera distortion and point reprojection residuals")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Camera diagnostic YAML")
    parser.add_argument("--headless", action="store_true", help="Export PNG, CSV, and JSON without opening a window")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for local diagnostic evidence")
    args = parser.parse_args(argv)
    config = load_diagnostic_config(args.config)
    if args.headless:
        command = shlex.join([sys.executable, *sys.argv])
        result = export_diagnostic(config, args.output_dir, [command])
        for measurement in result["results"]:
            print(
                f"{measurement.mode} k1={measurement.model_k1:+.2f} | "
                f"raw RMSE/p95={measurement.raw_metrics.rmse_px:.4f}/{measurement.raw_metrics.p95_px:.4f} px | "
                f"ideal RMSE/p95={measurement.ideal_metrics.rmse_px:.4f}/{measurement.ideal_metrics.p95_px:.4f} px"
            )
        print(f"Comparison: {result['image']}")
        print(f"Residuals:  {result['csv']}")
        print(f"Metadata:   {result['metadata']}")
        return 0

    CalibrationViewer(args.config, config).run()
    return 0
