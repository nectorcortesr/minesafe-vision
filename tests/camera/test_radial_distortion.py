from math import hypot
from pathlib import Path

import numpy as np
import pytest
import yaml

from minesafe.camera.distortion import RadialDistortionModel
from minesafe.camera.distortion_replay import DistortionReplay
from minesafe.domain.models import ZoneStatus


ROOT = Path(__file__).parents[2]


def test_zero_radial_coefficient_is_identity() -> None:
    model = RadialDistortionModel(400, 400, 320, 180, 0.0, image_size=(640, 360))
    point = (520.0, 180.0)
    assert model.distort_point(point) == pytest.approx(point)
    assert model.correct_point(point).point_px == pytest.approx(point)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[110:170, 210:275] = (20, 120, 240)
    assert np.max(np.abs(model.distort_image(image).astype(np.int16) - image)) <= 1
    assert np.max(np.abs(model.undistort_image(image).astype(np.int16) - image)) <= 1


def test_k1_minus_point_example_maps_520_to_505() -> None:
    model = RadialDistortionModel(400, 400, 320, 180, -0.30)
    assert model.distort_point((520.0, 180.0)) == pytest.approx((505.0, 180.0))


def test_iterative_correction_stays_within_half_pixel_over_trajectory() -> None:
    model = RadialDistortionModel(400, 400, 320, 180, -0.30, max_iterations=50)
    errors = []
    for frame in range(40):
        ideal = (440.0 + 4.0 * frame, 180.0)
        distorted = model.distort_point(ideal)
        corrected = model.correct_point(distorted, tolerance_px=1e-6).point_px
        errors.append(hypot(corrected[0] - ideal[0], corrected[1] - ideal[1]))
    assert max(errors) <= 0.5


def test_distortion_exit_and_baseline_delay_match_expected_frames() -> None:
    replay = DistortionReplay(ROOT / "configs" / "camera" / "distortion_replay.yaml")
    results = [replay.process(frame) for frame in range(replay.config.frames)]
    first_out = lambda name: next(item.frame_index for item in results if getattr(item, name) is ZoneStatus.OUTSIDE)
    assert first_out("ideal_status") == 18
    assert first_out("baseline_status") == 22
    assert first_out("corrected_status") == 18
    assert sum(item.ideal_status is not item.baseline_status for item in results) == 4
    assert sum(item.ideal_status is not item.corrected_status for item in results) == 0


def test_replay_reset_reloads_k1_from_config(tmp_path: Path) -> None:
    config_path = ROOT / "configs" / "camera" / "distortion_replay.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    copied_config = tmp_path / "distortion.yaml"
    copied_config.write_text(yaml.safe_dump(data), encoding="utf-8")
    replay = DistortionReplay(copied_config)
    assert replay.config.k1 == pytest.approx(-0.30)

    data["camera"]["k1"] = -0.15
    copied_config.write_text(yaml.safe_dump(data), encoding="utf-8")
    replay.reset()
    assert replay.config.k1 == pytest.approx(-0.15)
    assert replay.process(20).distorted_point_px == pytest.approx((512.5, 180.0))
