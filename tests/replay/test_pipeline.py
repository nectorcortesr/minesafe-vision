from pathlib import Path

import yaml

from minesafe.domain.models import ZoneStatus
from minesafe.replay.pipeline import ReplaySession


def _write_config(path: Path, vertices: list[list[int]]) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "video": {"width": 640, "height": 360, "fps": 20, "frames": 60},
                "zone": {"name": "Exclusion zone", "vertices_px": vertices},
                "detection": {"track_id": 1, "missing_frame": None},
            }
        ),
        encoding="utf-8",
    )


def test_detection_drop_at_requested_frame_produces_unknown() -> None:
    config_path = Path(__file__).parents[2] / "configs" / "replay" / "synthetic_demo.yaml"
    session = ReplaySession(config_path, missing_frame_override=25)
    result = session.process(25)
    assert result.detection is None
    assert result.status is ZoneStatus.UNKNOWN


def test_reset_reloads_zone_from_config(tmp_path: Path) -> None:
    config_path = tmp_path / "demo.yaml"
    original = [[200, 150], [320, 150], [320, 260], [200, 260]]
    shifted = [[200, 150], [320, 150], [320, 260], [180, 260]]
    _write_config(config_path, original)
    session = ReplaySession(config_path)
    assert session.vertices_px[-1] == (200.0, 260.0)

    _write_config(config_path, shifted)
    session.reset()
    assert session.vertices_px[-1] == (180.0, 260.0)
    states = [session.process(index).status for index in range(16, 18)]
    assert states == [ZoneStatus.OUTSIDE, ZoneStatus.INSIDE]
