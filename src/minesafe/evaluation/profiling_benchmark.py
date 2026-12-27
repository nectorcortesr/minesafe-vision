"""Profiling repeated profiling experiment for Event N=2 alerts and overlay caching."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from minesafe.evaluation.zone_states import ZoneState
from minesafe.evaluation.temporal_events import PolicyResult, score_policy
from minesafe.replay.event_fixture import EventReplayFixture, build_reference_states, build_rule_input, load_event_config
from minesafe.visualization.static_overlay import CachePreparation, FixedOverlayCache
from minesafe.evaluation.profiling import (
    ProfilingConfig,
    ProfiledReplay,
    TIMED_COLUMNS,
    collect_environment,
    load_profiling_config,
    profile_replay,
    summarize_rows,
    write_csv,
)
from minesafe.visualization.profiling import ProfilingViewer, play_video


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "evaluation" / "profiling.yaml"
DEFAULT_EVENT_CONFIG = PROJECT_ROOT / "configs" / "evaluation" / "event_benchmark.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "profiling"


def _reference_csv_rows(config, states: list[ZoneState], expected: PolicyResult) -> list[dict[str, Any]]:
    references = build_reference_states(config)
    alerts_by_confirmation = {alert.confirmation_frame: alert for alert in expected.alerts}
    result: list[dict[str, Any]] = []
    for index, state in enumerate(expected.timeline):
        event = alerts_by_confirmation.get(index)
        result.append(
            {
                "clip_id": "event-synthetic-state-fixture-v1",
                "frame": index,
                "timestamp_s": f"{index / config.fps:.3f}",
                "reference_state": references[index].value,
                "rule_input_state": states[index].value,
                "first_indication": state.first_indication,
                "alert_active": state.alert_active,
                "alert_id": state.alert_id or "",
                "confirmation": state.confirmation,
                "confirmed_event_id": event.alert_id if event else "",
                "confirmation_video_time_s": f"{index / config.fps:.3f}" if event else "",
            }
        )
    return result


def _invalidation_check(width: int, height: int, config: ProfilingConfig) -> dict[str, Any]:
    probe = FixedOverlayCache()
    first = probe.prepare(width, height, config.zone_vertices_px, config.grid_spacing_px)
    same = probe.prepare(width, height, config.zone_vertices_px, config.grid_spacing_px)
    wider = probe.prepare(width + 1, height, config.zone_vertices_px, config.grid_spacing_px)
    changed_polygon = tuple((x + 1.0, y) for x, y in config.zone_vertices_px)
    polygon = probe.prepare(width + 1, height, changed_polygon, config.grid_spacing_px)
    return {
        "initial_build": first.rebuilt,
        "same_key_reuses_cache": not same.rebuilt,
        "resolution_change_rebuilds": wider.rebuilt,
        "polygon_change_rebuilds": polygon.rebuilt,
        "rebuild_count": probe.rebuild_count,
    }


def _batch_rows(mode: str, rows: list[dict[str, Any]], batch: int, budget_ms: float) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode and int(row["batch"]) == batch]
    return {"mode": mode, "batch": batch, **summarize_rows(selected, budget_ms)}


def _write_mp4(path: Path, images: list[np.ndarray], fps: int) -> None:
    if not images:
        raise ValueError("Profiling profiled video needs at least one frame")
    height, width = images[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open Profiling MP4 writer for {path}")
    try:
        for frame in images:
            writer.write(frame)
    finally:
        writer.release()


def _print_summary(
    config: ProfilingConfig,
    cache_preparation: CachePreparation,
    mode_summaries: dict[str, dict[str, Any]],
    batch_summaries: list[dict[str, Any]],
    composition_reduction: float,
    fault: ProfiledReplay,
    fault_frame: int,
) -> None:
    print(
        f"Profiling: {config.clip_id}, resolution=640x360, {config.fps} fps, CPU; "
        f"3 batches x 5 replays per mode, one warmup per mode"
    )
    print(f"Batch mode order: base>cached, cached>base, base>cached; state reset at every replay")
    print(f"Cached fixed-layer preparation: {cache_preparation.elapsed_ms:.3f} ms ({cache_preparation.rebuilt=})")
    for stage in TIMED_COLUMNS:
        base = mode_summaries["base"]
        cached = mode_summaries["cached"]
        print(
            f"{stage}: base p50/p95={base[f'{stage}_p50']:.4f}/{base[f'{stage}_p95']:.4f} ms; "
            f"cache p50/p95={cached[f'{stage}_p50']:.4f}/{cached[f'{stage}_p95']:.4f} ms"
        )
    print(
        f"Composition p95 reduction, median of the three batch p95s: {composition_reduction:.1%}; "
        f">50 ms image-ready frames base={mode_summaries['base']['over_budget_frames']}/900, "
        f"cache={mode_summaries['cached']['over_budget_frames']}/900"
    )
    fault_rows = [row for row in fault.rows if int(row["frame"]) == fault_frame]
    fault_row = fault_rows[0]
    print(
        f"Injected pause: frame {fault_frame}, video t={fault_row['timestamp_s']} s, "
        f"measured image-ready={fault_row['image_ready_ms']:.3f} ms, "
        f"perception={fault_row['perception_ms']:.3f} ms, over budget={fault_row['over_budget']}"
    )
    confirmations = [
        f"{alert.alert_id}@frame {alert.confirmation_frame} ({alert.confirmation_frame/config.fps:.2f}s)"
        for alert in fault.alerts
    ]
    print(f"Functional equivalence: base/cache and injected replay match Event N=2 events: yes; {confirmations}")


def run_profile(
    profiling_config_path: Path,
    event_config_path: Path,
    output_dir: Path,
    injected_pause_frame_override: int | None = None,
    delay_ms_override: float | None = None,
) -> dict[str, Any]:
    config = load_profiling_config(profiling_config_path)
    event_config = load_event_config(event_config_path)
    if (event_config.frames, event_config.fps) != (config.frames, config.fps):
        raise ValueError("Profiling and Event fixture must have the same frame count and frame rate")
    if config.confirmation_frames != 2:
        raise ValueError("Profiling profiles the Event fixture with N=2")
    fault_frame = config.injected_pause_frame if injected_pause_frame_override is None else injected_pause_frame_override
    delay_ms = config.injected_delay_ms if delay_ms_override is None else delay_ms_override
    if not 0 <= fault_frame < config.frames or delay_ms < 0:
        raise ValueError("Profiling injected pause frame/duration is invalid")

    scene = EventReplayFixture(event_config)
    source_frames = [scene.render_input(index) for index in range(config.frames)]
    height, width = source_frames[0].shape[:2]
    if width != 640 or height != 360:
        raise ValueError(f"Profiling fixture resolution changed unexpectedly: {width}x{height}")
    input_states = build_rule_input(event_config)
    reference = score_policy(
        input_states,
        event_config.references,
        config.confirmation_frames,
        config.fps,
        event_config.temporal_iou_threshold,
    )
    reference_confirmations = [alert.confirmation_frame for alert in reference.alerts]
    if reference_confirmations != [11, 33]:
        raise AssertionError(f"Event N=2 reference confirmations changed: {reference_confirmations}")

    cache = FixedOverlayCache()
    cache_preparation = cache.prepare(width, height, config.zone_vertices_px, config.grid_spacing_px)
    warmups: dict[str, int] = {"base": 0, "cached": 0}
    for mode in ("base", "cached"):
        for warmup_index in range(config.warmup_replays_per_mode):
            profile_replay(
                mode, -1, warmup_index + 1, config, cache, source_frames, input_states, reference
            )
            warmups[mode] += 1

    rows_by_mode: dict[str, list[dict[str, Any]]] = {"base": [], "cached": []}
    final_replays: dict[str, ProfiledReplay] = {}
    mode_order: list[list[str]] = []
    for batch in range(1, config.batches + 1):
        order: list[Mode] = ["base", "cached"] if batch % 2 == 1 else ["cached", "base"]
        mode_order.append(list(order))
        for mode in order:
            for replay_index in range(1, config.replays_per_batch + 1):
                keep_frames = batch == config.batches and replay_index == config.replays_per_batch
                replay = profile_replay(
                    mode,
                    batch,
                    replay_index,
                    config,
                    cache,
                    source_frames,
                    input_states,
                    reference,
                    retain_frames=keep_frames,
                )
                rows_by_mode[mode].extend(replay.rows)
                if keep_frames:
                    final_replays[mode] = replay

    for mode in ("base", "cached"):
        if not final_replays[mode].functional_match:
            raise AssertionError(f"Profiling {mode} replay changed event outputs")
    for base_frame, cached_frame in zip(
        final_replays["base"].composed_frames,
        final_replays["cached"].composed_frames,
        strict=True,
    ):
        if not np.array_equal(base_frame, cached_frame):
            raise AssertionError("Base and cached modes did not produce identical composited frames")

    fault_replay = profile_replay(
        "cached",
        -2,
        1,
        config,
        cache,
        source_frames,
        input_states,
        reference,
        injected_pause_frame=fault_frame,
        injected_delay_ms=delay_ms,
        retain_frames=True,
    )
    cache_invalidations = _invalidation_check(width, height, config)
    if not all(
        (
            cache_invalidations["initial_build"],
            cache_invalidations["same_key_reuses_cache"],
            cache_invalidations["resolution_change_rebuilds"],
            cache_invalidations["polygon_change_rebuilds"],
        )
    ):
        raise AssertionError(f"Fixed overlay invalidation behavior failed: {cache_invalidations}")

    all_rows = rows_by_mode["base"] + rows_by_mode["cached"]
    batch_summaries = [
        _batch_rows(mode, all_rows, batch, config.budget_ms)
        for mode in ("base", "cached")
        for batch in range(1, config.batches + 1)
    ]
    mode_summaries = {
        mode: summarize_rows(rows_by_mode[mode], config.budget_ms)
        for mode in ("base", "cached")
    }
    base_batch_p95 = [float(row["composition_ms_p95"]) for row in batch_summaries if row["mode"] == "base"]
    cached_batch_p95 = [float(row["composition_ms_p95"]) for row in batch_summaries if row["mode"] == "cached"]
    base_median_p95 = statistics.median(base_batch_p95)
    cached_median_p95 = statistics.median(cached_batch_p95)
    composition_reduction = (base_median_p95 - cached_median_p95) / base_median_p95 if base_median_p95 else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "profiling_profile_raw.csv", all_rows)
    write_csv(output_dir / "profiling_batch_metrics.csv", batch_summaries)
    write_csv(output_dir / "profiling_fault_injection.csv", fault_replay.rows)
    write_csv(output_dir / "profiling_event_reference_n2.csv", _reference_csv_rows(event_config, input_states, reference))
    environment = collect_environment(width, height, config.fps, config.frames)
    metadata = {
        "clip_id": config.clip_id,
        "confirmation_frames": config.confirmation_frames,
        "measurement_clock": "time.perf_counter_ns",
        "entry_ready": "timestamp taken after source frame is available, before the synthetic observation adapter",
        "perception_end": "timestamp after reading the Event state fixture; no detector inference is used",
        "rule_end": "timestamp after StreamingTemporalRule.update returns the frame alert state",
        "visual_ready": "timestamp after fixed overlay and dynamic annotation composition finishes",
        "excluded": ["capture and source rendering", "upstream queue", "pause/fps wait", "GUI", "CSV/PNG/MP4 writing"],
        "environment": environment,
        "warmups_excluded": warmups,
        "measured_batches": config.batches,
        "replays_per_mode_per_batch": config.replays_per_batch,
        "mode_order_by_batch": mode_order,
        "cache_prepare_ms": cache_preparation.elapsed_ms,
        "cache_rebuild_count_during_profile": cache.rebuild_count,
        "cache_invalidation_check": cache_invalidations,
        "equivalent_alerts": [
            {"alert_id": alert.alert_id, "first_indication_frame": alert.first_indication_frame,
             "confirmation_frame": alert.confirmation_frame, "confirmation_time_s": alert.confirmation_frame / config.fps}
            for alert in reference.alerts
        ],
        "state_and_event_equivalence": True,
        "composed_pixel_equivalence": True,
        "budget_ms": config.budget_ms,
        "fault_injection": {"frame": fault_frame, "delay_ms": delay_ms, "stage": "synthetic perception fixture adapter"},
        "mode_summary": mode_summaries,
        "median_batch_p95_composition_ms": {"base": base_median_p95, "cached": cached_median_p95},
        "composition_p95_reduction": composition_reduction,
    }
    with (output_dir / "profiling_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with (output_dir / "profiling_environment.json").open("w", encoding="utf-8") as handle:
        json.dump(environment, handle, indent=2)

    visualizer = ProfilingViewer()
    base_final = final_replays["base"]
    cached_final = final_replays["cached"]
    representative_frame = 11
    base_rows_by_frame = {int(row["frame"]): row for row in base_final.rows}
    cached_rows_by_frame = {int(row["frame"]): row for row in cached_final.rows}
    comparison_frames: list[np.ndarray] = []
    for index in range(config.frames):
        comparison_frames.append(
            visualizer.render_comparison(
                index,
                base_final.composed_frames[index],
                cached_final.composed_frames[index],
                base_rows_by_frame[index],
                cached_rows_by_frame[index],
                mode_summaries["base"],
                mode_summaries["cached"],
                cache_preparation.elapsed_ms,
                composition_reduction,
            )
        )
    if not cv2.imwrite(str(output_dir / "profiling_comparison.png"), comparison_frames[representative_frame]):
        raise RuntimeError("Could not write Profiling comparison PNG")
    fault_row = next(row for row in fault_replay.rows if int(row["frame"]) == fault_frame)
    fault_summary = summarize_rows(fault_replay.rows, config.budget_ms)
    base_fault_frame = base_final.composed_frames[fault_frame]
    if not cv2.imwrite(
        str(output_dir / "profiling_fault_injection.png"),
        visualizer.render_comparison(
            fault_frame,
            base_fault_frame,
            fault_replay.composed_frames[fault_frame],
            base_rows_by_frame[fault_frame],
            fault_row,
            mode_summaries["base"],
            fault_summary,
            cache_preparation.elapsed_ms,
            composition_reduction,
            fault_injected=True,
        ),
    ):
        raise RuntimeError("Could not write Profiling fault-injection PNG")
    _write_mp4(output_dir / "profiling_profiled_replay.mp4", comparison_frames, config.fps)
    _print_summary(config, cache_preparation, mode_summaries, batch_summaries, composition_reduction, fault_replay, fault_frame)
    print(f"Event reference CSV: {output_dir / 'profiling_event_reference_n2.csv'} (confirmations at frames 11 and 33)")
    print(f"Artifacts: {output_dir}")
    return {
        "metadata": metadata,
        "rows_by_mode": rows_by_mode,
        "batch_summaries": batch_summaries,
        "mode_summaries": mode_summaries,
        "fault_replay": fault_replay,
        "comparison_reduction": composition_reduction,
        "video_path": output_dir / "profiling_profiled_replay.mp4",
    }


def run_fault_only(
    profiling_config_path: Path,
    event_config_path: Path,
    output_dir: Path,
    injected_pause_frame: int,
    delay_ms: float | None = None,
) -> dict[str, Any]:
    """Repeat only the faulted replay, leaving the three-batch benchmark intact."""
    config = load_profiling_config(profiling_config_path)
    event_config = load_event_config(event_config_path)
    if (event_config.frames, event_config.fps) != (config.frames, config.fps):
        raise ValueError("Profiling and Event fixture must have the same frame count and frame rate")
    if config.confirmation_frames != 2:
        raise ValueError("Profiling profiles the Event fixture with N=2")
    injected_delay_ms = config.injected_delay_ms if delay_ms is None else delay_ms
    if not 0 <= injected_pause_frame < config.frames or injected_delay_ms < 0:
        raise ValueError("Profiling injected pause frame/duration is invalid")
    scene = EventReplayFixture(event_config)
    source_frames = [scene.render_input(index) for index in range(config.frames)]
    states = build_rule_input(event_config)
    expected = score_policy(
        states,
        event_config.references,
        config.confirmation_frames,
        config.fps,
        event_config.temporal_iou_threshold,
    )
    cache = FixedOverlayCache()
    cache_preparation = cache.prepare(
        source_frames[0].shape[1], source_frames[0].shape[0], config.zone_vertices_px, config.grid_spacing_px
    )
    replay = profile_replay(
        "cached",
        -2,
        1,
        config,
        cache,
        source_frames,
        states,
        expected,
        injected_pause_frame=injected_pause_frame,
        injected_delay_ms=injected_delay_ms,
        retain_frames=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "profiling_fault_injection.csv", replay.rows)
    write_csv(output_dir / "profiling_event_reference_n2.csv", _reference_csv_rows(event_config, states, expected))
    row = replay.rows[injected_pause_frame]
    confirmations = [
        f"frame {alert.confirmation_frame} ({alert.confirmation_frame/config.fps:.2f}s)"
        for alert in replay.alerts
    ]
    image = ProfilingViewer().render_fault_frame(
        replay.composed_frames[injected_pause_frame], row, config.budget_ms, confirmations
    )
    image_path = output_dir / "profiling_fault_injection.png"
    if not cv2.imwrite(str(image_path), image):
        raise RuntimeError(f"Could not write Profiling fault-only PNG: {image_path}")
    metadata = {
        "mode": "fault_only",
        "clip_id": config.clip_id,
        "frame": injected_pause_frame,
        "video_timestamp_s": injected_pause_frame / config.fps,
        "delay_ms": injected_delay_ms,
        "delay_stage": "synthetic perception fixture adapter",
        "perception_ms": row["perception_ms"],
        "rule_ms": row["rule_ms"],
        "composition_ms": row["composition_ms"],
        "image_ready_ms": row["image_ready_ms"],
        "over_budget": row["over_budget"],
        "confirmation_frames": [alert.confirmation_frame for alert in replay.alerts],
        "confirmation_video_times_s": [alert.confirmation_frame / config.fps for alert in replay.alerts],
        "event_equivalence": replay.functional_match,
        "cache_prepare_ms": cache_preparation.elapsed_ms,
        "environment": collect_environment(source_frames[0].shape[1], source_frames[0].shape[0], config.fps, config.frames),
    }
    with (output_dir / "profiling_fault_only_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(
        f"Fault-only replay: frame {injected_pause_frame}, t={injected_pause_frame/config.fps:.3f}s, "
        f"pause={injected_delay_ms:.1f}ms, image_ready={row['image_ready_ms']:.3f}ms, "
        f">{config.budget_ms:.0f}ms={row['over_budget']}"
    )
    print(f"Confirmations remain at frames {[alert.confirmation_frame for alert in replay.alerts]} / {confirmations}")
    print(f"Artifacts: {output_dir}")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile Event replay decision and overlay stages")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--event-config", type=Path, default=DEFAULT_EVENT_CONFIG)
    parser.add_argument("--headless", action="store_true", help="export profiling results without opening a window")
    parser.add_argument("--fault-only", action="store_true", help="run only the injected-delay replay")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--injected-pause-frame", type=int, help="move the single 60 ms fault from frame 10 to a selected frame")
    parser.add_argument("--delay-ms", type=float, help="override the injected pause duration")
    args = parser.parse_args(argv)
    if args.fault_only:
        if not args.headless:
            parser.error("--fault-only requires --headless")
        config = load_profiling_config(args.config)
        frame = config.injected_pause_frame if args.injected_pause_frame is None else args.injected_pause_frame
        run_fault_only(args.config, args.event_config, args.output_dir, frame, args.delay_ms)
        return 0
    result = run_profile(args.config, args.event_config, args.output_dir, args.injected_pause_frame, args.delay_ms)
    if not args.headless:
        play_video(result["video_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
