"""Uncertainty runner: noise, uncertainty bands, metrics, and reproducible exports."""

from __future__ import annotations

from minesafe.paths import PROJECT_ROOT

import argparse
from pathlib import Path

import cv2

from minesafe.evaluation.uncertainty_metrics import UncertaintyRun, evaluate_scenario, write_metrics_csv, write_replay_csv
from minesafe.replay.noisy_position_source import UncertaintyConfig, load_uncertainty_config
from minesafe.visualization.uncertainty import UncertaintyViewer


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "evaluation" / "uncertainty_replay.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "uncertainty"


def _selected_runs(
    config: UncertaintyConfig,
    scenario_name: str | None,
    sigma_band_m: float | None,
    missing_frame: int | None,
) -> list[UncertaintyRun]:
    names = [scenario_name] if scenario_name else ["near", "far", "biased"]
    if any(name not in config.scenarios for name in names):
        raise ValueError(f"Unknown Uncertainty scenario. Available: {', '.join(config.scenarios)}")
    if missing_frame is not None and not 0 <= missing_frame < config.frames:
        raise ValueError(f"missing frame must be in [0, {config.frames - 1}]")
    return [
        evaluate_scenario(config.scenarios[name], config, sigma_band_m, missing_frame)
        for name in names
    ]


def _write_png(path: Path, runs: list[UncertaintyRun], frame_index: int, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = UncertaintyViewer().render(runs, frame_index, fps)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write Uncertainty comparison PNG: {path}")


def _print_metrics(run: UncertaintyRun) -> None:
    m = run.metrics
    binary_rate = m.binary_false_inside / m.observed_frames if m.observed_frames else 0.0
    band_rate = m.band_false_inside / m.observed_frames if m.observed_frames else 0.0
    print(
        f"{run.scenario.name}: false INSIDE binary={m.binary_false_inside}/{m.observed_frames} "
        f"({binary_rate:.1%}), band={m.band_false_inside}/{m.observed_frames} ({band_rate:.1%}); "
        f"firm={m.firm_decisions}/{m.observed_frames} ({m.firm_decision_rate:.1%}); "
        f"empirical band coverage={m.band_coverage_count}/{m.observed_frames} "
        f"({m.empirical_band_coverage:.1%}), sigma_band={run.sigma_band_m:.3f} m"
    )


def run_headless(
    config_path: Path,
    output_dir: Path,
    scenario_name: str | None = None,
    sigma_band_m: float | None = None,
    missing_frame: int | None = None,
) -> int:
    config = load_uncertainty_config(config_path)
    runs = _selected_runs(config, scenario_name, sigma_band_m, missing_frame)
    for run in runs:
        _print_metrics(run)
        write_replay_csv(output_dir / f"uncertainty_{run.scenario.name}.csv", run)
    write_metrics_csv(output_dir / "uncertainty_metrics.csv", runs)
    if scenario_name is None and missing_frame is None:
        # Preserve the nominal 400/400 metrics, while also exporting a distinct
        # dropout replay that demonstrates NOT_OBSERVED at a stable timestamp.
        dropout = evaluate_scenario(
            config.scenarios["near"], config, sigma_band_m, config.missing_frame
        )
        write_replay_csv(output_dir / "uncertainty_missing_observation.csv", dropout)
        print(
            f"missing observation: frame {config.missing_frame}, "
            f"t={config.missing_frame/config.fps:.3f} s, state={dropout.frames[config.missing_frame].band_state.value}"
        )
    _write_png(output_dir / "uncertainty_uncertainty_comparison.png", runs, config.comparison_frame, config.fps)
    print(f"Artifacts: {output_dir}")
    return 0


def run_interactive(config_path: Path, sigma_override: float | None = None) -> int:
    config = load_uncertainty_config(config_path)
    sigma = config.sigma_band_m if sigma_override is None else sigma_override
    runs = _selected_runs(config, None, sigma, None)
    frame_index = 0
    paused = False
    visualizer = UncertaintyViewer()
    window = "MineSafe Vision | Uncertainty Uncertainty"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            cv2.imshow(window, visualizer.render(runs, frame_index, config.fps))
            key = cv2.waitKey(0 if paused else max(1, int(round(1000 / config.fps)))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("n") and paused:
                frame_index = min(frame_index + 1, config.frames - 1)
            elif key == ord("r"):
                config = load_uncertainty_config(config_path)
                sigma = config.sigma_band_m if sigma_override is None else sigma_override
                runs = _selected_runs(config, None, sigma, None)
                frame_index = 0
            elif not paused:
                frame_index = (frame_index + 1) % config.frames
    finally:
        cv2.destroyWindow(window)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay the Uncertainty synthetic uncertainty experiment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true", help="write CSV/PNG without opening a window")
    parser.add_argument("--scenario", choices=("near", "far", "biased"))
    parser.add_argument("--sigma-band", type=float, help="override sigma_band_m; reuses the same seeded samples")
    parser.add_argument("--missing-frame", type=int, help="omit this one sensor measurement")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.sigma_band is not None and args.sigma_band < 0:
        parser.error("--sigma-band must be non-negative")
    if args.headless:
        return run_headless(args.config, args.output_dir, args.scenario, args.sigma_band, args.missing_frame)
    if args.scenario or args.missing_frame is not None:
        parser.error("--scenario and --missing-frame are supported in --headless mode only")
    return run_interactive(args.config, args.sigma_band)


if __name__ == "__main__":
    raise SystemExit(main())
