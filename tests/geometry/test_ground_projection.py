from math import hypot
from pathlib import Path

import pytest
import yaml

from minesafe.geometry.ground_projection import GroundProjectionReplay, fixed_scale_image_to_ground, ground_point_in_zone, ground_to_image
from minesafe.domain.models import ZoneStatus


ROOT = Path(__file__).parents[2]
CONFIG = ROOT / "configs" / "geometry" / "ground_projection.yaml"


def test_reserved_points_are_recovered_by_image_to_ground_homography() -> None:
    replay = GroundProjectionReplay(CONFIG)
    for true_point in replay.config.reserved_points_m:
        image_point = ground_to_image(replay.config, true_point)
        homography_point = replay.homography.image_to_ground(image_point)
        error = hypot(homography_point[0] - true_point[0], homography_point[1] - true_point[1])
        assert error <= replay.config.validation_tolerance_m
        assert true_point not in replay.config.ground_points_m

    true_point = (1.0, 5.0)
    fixed_scale_point = fixed_scale_image_to_ground(replay.config, ground_to_image(replay.config, true_point))
    assert fixed_scale_point == pytest.approx((2 / 3, 10 / 3), abs=0.01)


def test_ground_zone_includes_edges_with_documented_tolerance() -> None:
    replay = GroundProjectionReplay(CONFIG)
    assert ground_point_in_zone((-0.5, 4.0), replay.config)
    assert ground_point_in_zone((0.5 + 0.5e-9, 6.0), replay.config)
    assert not ground_point_in_zone((0.5 + 2e-9, 6.0), replay.config)


def test_homography_detects_frame_10_crossing_and_fixed_scale_misses_it() -> None:
    replay = GroundProjectionReplay(CONFIG)
    results = [replay.process(index) for index in range(replay.config.frames)]
    first_homography_inside = next(r.frame_index for r in results if r.homography_status is ZoneStatus.INSIDE)
    assert first_homography_inside == 10
    assert all(r.fixed_scale_status is ZoneStatus.OUTSIDE for r in results)
    assert results[15].true_ground_m == pytest.approx((0.0, 5.0))
    assert results[15].homography_status is ZoneStatus.INSIDE
    assert results[15].fixed_scale_status is ZoneStatus.OUTSIDE


def test_missing_detection_is_unknown_and_has_no_position_error() -> None:
    replay = GroundProjectionReplay(CONFIG, missing_frame_override=15)
    result = replay.process(15)
    assert result.video_time_s == pytest.approx(0.75)
    assert result.reference_status is ZoneStatus.INSIDE
    assert result.homography_status is ZoneStatus.UNKNOWN
    assert result.fixed_scale_status is ZoneStatus.UNKNOWN
    assert result.homography_ground_m is None
    assert result.fixed_scale_ground_m is None
    assert result.homography_error_m is None
    assert result.fixed_scale_error_m is None


def test_replay_reset_reloads_trajectory_depth_from_config(tmp_path: Path) -> None:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config_path = tmp_path / "ground_projection.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    replay = GroundProjectionReplay(config_path)
    data["trajectory"]["y_m"] = 8.0
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    replay.reset()
    results = [replay.process(index) for index in range(replay.config.frames)]
    assert all(item.homography_status is ZoneStatus.OUTSIDE for item in results)
    assert next(item.frame_index for item in results if item.fixed_scale_status is ZoneStatus.INSIDE) == 6
    assert results[15].fixed_scale_ground_m[1] == pytest.approx(8 / 1.8)
