from __future__ import annotations

from pathlib import Path

import numpy as np

from minesafe.evaluation.temporal_events import score_policy
from minesafe.replay.event_fixture import EventReplayFixture, build_rule_input, load_event_config
from minesafe.visualization.static_overlay import FixedOverlayCache, compose_base, compose_cached
from minesafe.evaluation.profiling import load_profiling_config, profile_replay


ROOT = Path(__file__).parents[2]


def test_fixed_overlay_cache_reuses_and_invalidates_key() -> None:
    config = load_profiling_config(ROOT / "configs" / "evaluation" / "profiling.yaml")
    cache = FixedOverlayCache()
    assert cache.prepare(640, 360, config.zone_vertices_px, config.grid_spacing_px).rebuilt
    assert not cache.prepare(640, 360, config.zone_vertices_px, config.grid_spacing_px).rebuilt
    assert cache.prepare(641, 360, config.zone_vertices_px, config.grid_spacing_px).rebuilt
    shifted = tuple((x + 1, y) for x, y in config.zone_vertices_px)
    assert cache.prepare(641, 360, shifted, config.grid_spacing_px).rebuilt
    assert cache.rebuild_count == 3


def test_cached_composition_is_pixel_identical_to_redrawing() -> None:
    config = load_profiling_config(ROOT / "configs" / "evaluation" / "profiling.yaml")
    event_config = load_event_config(ROOT / "configs" / "evaluation" / "event_benchmark.yaml")
    source = EventReplayFixture(event_config).render_input(11)
    cache = FixedOverlayCache()
    cache.prepare(source.shape[1], source.shape[0], config.zone_vertices_px, config.grid_spacing_px)
    base = compose_base(source, config.zone_vertices_px, config.grid_spacing_px)
    cached = compose_cached(source, cache)
    assert np.array_equal(base, cached)


def test_cached_composition_matches_on_varied_backgrounds() -> None:
    config = load_profiling_config(ROOT / "configs" / "evaluation" / "profiling.yaml")
    cache = FixedOverlayCache()
    cache.prepare(640, 360, config.zone_vertices_px, config.grid_spacing_px)
    rng = np.random.default_rng(41)
    for background in (
        np.zeros((360, 640, 3), dtype=np.uint8),
        np.full((360, 640, 3), 255, dtype=np.uint8),
        rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8),
    ):
        assert np.array_equal(
            compose_base(background, config.zone_vertices_px, config.grid_spacing_px),
            compose_cached(background, cache),
        )


def test_profile_modes_keep_same_confirmation_frames_and_timestamps() -> None:
    config = load_profiling_config(ROOT / "configs" / "evaluation" / "profiling.yaml")
    event_config = load_event_config(ROOT / "configs" / "evaluation" / "event_benchmark.yaml")
    scene = EventReplayFixture(event_config)
    source = [scene.render_input(i) for i in range(event_config.frames)]
    states = build_rule_input(event_config)
    reference = score_policy(states, event_config.references, 2, 20, event_config.temporal_iou_threshold)
    cache = FixedOverlayCache()
    cache.prepare(640, 360, config.zone_vertices_px, config.grid_spacing_px)
    base = profile_replay("base", 1, 1, config, cache, source, states, reference, retain_frames=True)
    cached = profile_replay("cached", 1, 1, config, cache, source, states, reference, retain_frames=True)
    assert [event.confirmation_frame for event in base.alerts] == [11, 33]
    assert [event.confirmation_frame / config.fps for event in cached.alerts] == [0.55, 1.65]
    assert all(np.array_equal(a, b) for a, b in zip(base.composed_frames, cached.composed_frames, strict=True))


def test_single_injected_pause_is_at_selected_frame_and_keeps_video_time() -> None:
    config = load_profiling_config(ROOT / "configs" / "evaluation" / "profiling.yaml")
    event_config = load_event_config(ROOT / "configs" / "evaluation" / "event_benchmark.yaml")
    scene = EventReplayFixture(event_config)
    source = [scene.render_input(i) for i in range(event_config.frames)]
    states = build_rule_input(event_config)
    reference = score_policy(states, event_config.references, 2, 20, event_config.temporal_iou_threshold)
    cache = FixedOverlayCache()
    cache.prepare(640, 360, config.zone_vertices_px, config.grid_spacing_px)
    run = profile_replay(
        "cached", 0, 1, config, cache, source, states, reference,
        injected_pause_frame=33, injected_delay_ms=60.0,
    )
    delayed = next(row for row in run.rows if row["frame"] == 33)
    assert delayed["injected_delay_ms"] == 60.0
    assert delayed["image_ready_ms"] >= 60.0
    assert delayed["over_budget"] is True
    assert [event.confirmation_frame for event in run.alerts] == [11, 33]
    assert run.alerts[1].confirmation_frame / config.fps == 1.65
