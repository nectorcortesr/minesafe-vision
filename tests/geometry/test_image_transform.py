from pathlib import Path

import pytest

from minesafe.geometry.resize_replay import ResizeReplay
from minesafe.domain.models import ZoneStatus
from minesafe.geometry.image_transform import LetterboxTransform


ROOT = Path(__file__).parents[2]


def make_replay(canvas_size: tuple[int, int] | None = None, missing_frame: int | None = None) -> ResizeReplay:
    return ResizeReplay(
        base_config_path=ROOT / "configs" / "replay" / "synthetic_demo.yaml",
        resize_config_path=ROOT / "configs" / "geometry" / "resize_diagnostic.yaml",
        canvas_size_override=canvas_size,
        missing_frame=missing_frame,
    )


def test_example_point_maps_to_letterboxed_coordinates() -> None:
    transform = LetterboxTransform.fit((640, 360), (320, 240))
    assert transform.forward_point((200, 220)) == pytest.approx((100, 140))
    assert transform.scale == pytest.approx(0.5)
    assert transform.offset_px == pytest.approx((0, 30))


def test_transform_round_trip_recovers_source_point() -> None:
    transform = LetterboxTransform.fit((640, 360), (320, 240))
    point = (274.25, 188.75)
    assert transform.inverse_point(transform.forward_point(point)) == pytest.approx(point)


def test_corrected_transform_preserves_all_crossing_states() -> None:
    replay = make_replay()
    results = [replay.process(frame) for frame in range(replay.session.config.frames)]
    assert all(result.corrected_status is result.reference_status for result in results)
    assert next(result.frame_index for result in results if result.reference_status is ZoneStatus.INSIDE) == 20
    assert next(result.frame_index for result in results if result.corrected_status is ZoneStatus.INSIDE) == 20
    assert not any(result.defective_status is ZoneStatus.INSIDE for result in results)


def test_missing_detection_remains_unknown_in_all_views() -> None:
    replay = make_replay(missing_frame=25)
    result = replay.process(25)
    assert result.detection is None
    assert result.reference_status is ZoneStatus.UNKNOWN
    assert result.corrected_status is ZoneStatus.UNKNOWN
    assert result.defective_status is ZoneStatus.UNKNOWN


def test_480_by_320_canvas_has_expected_scale_offset_and_point() -> None:
    transform = LetterboxTransform.fit((640, 360), (480, 320))
    assert transform.scale == pytest.approx(0.75)
    assert transform.offset_px == pytest.approx((0, 25))
    assert transform.forward_point((200, 220)) == pytest.approx((150, 190))
