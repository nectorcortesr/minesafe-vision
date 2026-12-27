from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from minesafe.camera.reprojection import CameraIntrinsics, evaluate_modes, make_calibration_grid
from minesafe.camera.reprojection_diagnostic import load_diagnostic_config
from minesafe.visualization.camera_reprojection import CalibrationViewer


def test_center_landmark_has_no_radial_displacement() -> None:
    config = load_diagnostic_config()
    grid = make_calibration_grid(config.intrinsics)
    center = grid.point_ids.index("grid_r02_c03")

    np.testing.assert_allclose(grid.ideal_px[center], (320.0, 180.0), atol=1e-12)
    np.testing.assert_allclose(grid.observed_px[center], (320.0, 180.0), atol=1e-12)


def test_grid_is_stable_and_contains_35_landmarks() -> None:
    config = load_diagnostic_config()
    first = make_calibration_grid(config.intrinsics)
    second = make_calibration_grid(config.intrinsics)

    assert len(first.point_ids) == 35
    assert first.point_ids == second.point_ids
    np.testing.assert_array_equal(first.xyz_m, second.xyz_m)


def test_peripheral_negative_radial_distortion_moves_point_toward_center() -> None:
    camera = CameraIntrinsics()
    x_normalized = 1.30 / 2.0
    scale = 1.0 - 0.20 * x_normalized**2
    observed_x = camera.cx + camera.fx * x_normalized * scale

    assert observed_x == pytest.approx(558.03, abs=0.01)
    assert observed_x < camera.cx + camera.fx * x_normalized


def test_pinhole_and_correct_model_metrics_meet_both_panel_thresholds() -> None:
    config = load_diagnostic_config()
    grid = make_calibration_grid(config.intrinsics)
    a, b, c = evaluate_modes(grid, config.intrinsics, config.model_k1, config.challenge_k1)

    assert a.raw_metrics.rmse_px >= 5.0
    assert a.ideal_metrics.rmse_px >= 5.0
    assert b.raw_metrics.rmse_px <= 0.10
    assert b.ideal_metrics.rmse_px <= 0.10
    assert c.raw_metrics.rmse_px >= 2.0
    assert c.ideal_metrics.rmse_px >= 2.0
    assert c.raw_metrics.errors_px.max() > c.raw_metrics.errors_px[grid.point_ids.index("grid_r02_c03")]
    assert c.ideal_metrics.errors_px.max() > c.ideal_metrics.errors_px[grid.point_ids.index("grid_r02_c03")]
    center = grid.point_ids.index("grid_r02_c03")
    assert c.raw_metrics.errors_px[center] == pytest.approx(0.0, abs=1e-10)
    assert c.ideal_metrics.errors_px[center] == pytest.approx(0.0, abs=1e-10)


def test_yaml_reload_changes_model_without_changing_the_sample(tmp_path: Path) -> None:
    original = load_diagnostic_config()
    config_path = tmp_path / "reprojection.yaml"
    document = {
        "image": {"width": 640, "height": 360},
        "camera": {"fx_px": 400.0, "fy_px": 400.0, "cx_px": 320.0, "cy_px": 180.0},
        "model": {"k1": -0.20},
        "evaluation": {"challenge_k1": -0.10},
        "sample": {"id": original.sample_id},
    }
    config_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    viewer = CalibrationViewer(config_path, original)
    original_ids = viewer.grid.point_ids
    original_xyz = viewer.grid.xyz_m.copy()
    document["model"]["k1"] = -0.10
    config_path.write_text(yaml.safe_dump(document), encoding="utf-8")

    viewer._reload()
    changed = viewer._result("B_CONFIGURED")

    assert viewer.error_message is None
    assert viewer.config.model_k1 == pytest.approx(-0.10)
    assert viewer.grid.point_ids == original_ids
    np.testing.assert_array_equal(viewer.grid.xyz_m, original_xyz)
    assert changed.raw_metrics.rmse_px >= 2.0
    assert viewer.render_current().shape == (508, 1280, 3)


