from __future__ import annotations

from pathlib import Path

import yaml

from minesafe.f08_source import load_f08_config
from minesafe.f10_session import F10Session, load_f10_settings


ROOT = Path(__file__).parents[1]


def make_session(config_path: Path | None = None) -> F10Session:
    path = config_path or ROOT / "configs" / "f10.yaml"
    settings = load_f10_settings(path)
    source_path = Path(settings.source_config)
    if not source_path.is_absolute():
        source_path = ROOT / "configs" / source_path
    source = load_f08_config(source_path)
    return F10Session(settings, source, path)


def confirmation_frames(session: F10Session) -> list[int]:
    return [alert.confirmation_frame for alert in session.result.alerts]


def test_default_n2_fixture_matches_f08_confirmations() -> None:
    session = make_session()
    assert session.active_n == 2
    assert confirmation_frames(session) == [11, 33]
    assert [alert.confirmation_frame / session.settings.fps for alert in session.result.alerts] == [0.55, 1.65]


def test_valid_threshold_reload_resets_replay_and_temporal_state(tmp_path: Path) -> None:
    settings_path = tmp_path / "f10.yaml"
    settings_path.write_text((ROOT / "configs" / "f10.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    session = make_session(settings_path)
    session.set_frame(17)
    data = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    data["rule"]["confirmation_frames"] = 3
    settings_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    assert session.reload_from_file(settings_path)
    assert session.active_n == 3
    assert session.frame_index == 0
    assert confirmation_frames(session) == [12]
    assert session.result.missed_reference_ids == ("crossing_brief",)


def test_invalid_zero_reload_preserves_active_config_and_frame(tmp_path: Path) -> None:
    invalid_path = tmp_path / "f10-invalid.yaml"
    invalid_path.write_text(
        yaml.safe_dump(
            {
                "replay": {
                    "clip_id": "f08-synthetic-state-fixture-v1",
                    "source_config": "f08.yaml",
                    "frames": 60,
                    "fps": 20,
                    "time_base_s": 0.0,
                },
                "rule": {"confirmation_frames": 0},
            }
        ),
        encoding="utf-8",
    )
    session = make_session()
    session.set_frame(17)
    before = confirmation_frames(session)

    assert not session.reload_from_file(invalid_path)
    assert session.active_n == 2
    assert session.frame_index == 17
    assert confirmation_frames(session) == before
    assert "positive integer" in (session.last_error or "")


def test_repeated_n2_reload_reproduces_frame_and_time_signature(tmp_path: Path) -> None:
    settings_path = tmp_path / "f10.yaml"
    settings_path.write_text((ROOT / "configs" / "f10.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    session = make_session(settings_path)
    first = [(event.confirmation_frame, event.confirmation_frame / 20) for event in session.result.alerts]
    assert session.apply_confirmation_frames(3)
    assert confirmation_frames(session) == [12]
    assert session.apply_confirmation_frames(2)
    repeated = [(event.confirmation_frame, event.confirmation_frame / 20) for event in session.result.alerts]
    assert repeated == first == [(11, 0.55), (33, 1.65)]


def test_threshold_must_be_an_integer_greater_than_zero() -> None:
    session = make_session()
    session.set_frame(9)
    for invalid in (0, -1, 1.5, True, "2"):
        assert not session.apply_confirmation_frames(invalid)
        assert session.active_n == 2
        assert session.frame_index == 9
