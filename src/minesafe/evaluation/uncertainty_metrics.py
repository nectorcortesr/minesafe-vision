"""Metrics, per-frame CSVs, and summary export for Uncertainty."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from minesafe.evaluation.zone_states import ZoneState, classify_band, classify_binary
from minesafe.replay.noisy_position_source import UncertaintyConfig, UncertaintyScenario, MeasurementFrame, generate_measurements


@dataclass(frozen=True)
class EvaluatedFrame:
    measurement: MeasurementFrame
    binary_state: ZoneState
    band_state: ZoneState
    band_lower_m: float | None
    band_upper_m: float | None


@dataclass(frozen=True)
class UncertaintyMetrics:
    scenario: str
    total_frames: int
    observed_frames: int
    binary_false_inside: int
    band_false_inside: int
    firm_decisions: int
    firm_decision_rate: float
    band_coverage_count: int
    empirical_band_coverage: float


@dataclass(frozen=True)
class UncertaintyRun:
    scenario: UncertaintyScenario
    frames: list[EvaluatedFrame]
    metrics: UncertaintyMetrics
    sigma_band_m: float


def evaluate_scenario(
    scenario: UncertaintyScenario,
    config: UncertaintyConfig,
    sigma_band_m: float | None = None,
    missing_frame: int | None = None,
) -> UncertaintyRun:
    band_sigma = config.sigma_band_m if sigma_band_m is None else sigma_band_m
    samples = generate_measurements(
        scenario, config.frames, config.fps, config.noise_sigma_m, missing_frame=missing_frame
    )
    rows: list[EvaluatedFrame] = []
    for sample in samples:
        band_state, lower, upper = classify_band(
            sample.x_observed_m, band_sigma, config.confidence_multiplier
        )
        rows.append(
            EvaluatedFrame(
                measurement=sample,
                binary_state=classify_binary(sample.x_observed_m),
                band_state=band_state,
                band_lower_m=lower,
                band_upper_m=upper,
            )
        )
    observed = [row for row in rows if row.measurement.x_observed_m is not None]
    false_binary = sum(
        row.binary_state == ZoneState.INSIDE and row.measurement.x_real_m > 0.0 for row in observed
    )
    false_band = sum(
        row.band_state == ZoneState.INSIDE and row.measurement.x_real_m > 0.0 for row in observed
    )
    firm = sum(row.band_state in {ZoneState.INSIDE, ZoneState.OUTSIDE} for row in observed)
    covered = sum(
        row.band_lower_m is not None
        and row.band_upper_m is not None
        and row.band_lower_m <= row.measurement.x_real_m <= row.band_upper_m
        for row in observed
    )
    observed_count = len(observed)
    metrics = UncertaintyMetrics(
        scenario=scenario.name,
        total_frames=len(rows),
        observed_frames=observed_count,
        binary_false_inside=false_binary,
        band_false_inside=false_band,
        firm_decisions=firm,
        firm_decision_rate=firm / observed_count if observed_count else 0.0,
        band_coverage_count=covered,
        empirical_band_coverage=covered / observed_count if observed_count else 0.0,
    )
    return UncertaintyRun(scenario, rows, metrics, band_sigma)


def write_replay_csv(path: str | Path, run: UncertaintyRun) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "frame",
        "timestamp_s",
        "x_real_m_reference",
        "x_observed_m",
        "band_lower_m",
        "band_upper_m",
        "binary_state",
        "band_state",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in run.frames:
            measurement = row.measurement
            writer.writerow(
                {
                    "frame": measurement.frame_index,
                    "timestamp_s": f"{measurement.timestamp_s:.3f}",
                    "x_real_m_reference": f"{measurement.x_real_m:.6f}",
                    "x_observed_m": "" if measurement.x_observed_m is None else f"{measurement.x_observed_m:.6f}",
                    "band_lower_m": "" if row.band_lower_m is None else f"{row.band_lower_m:.6f}",
                    "band_upper_m": "" if row.band_upper_m is None else f"{row.band_upper_m:.6f}",
                    "binary_state": row.binary_state.value,
                    "band_state": row.band_state.value,
                }
            )


def write_metrics_csv(path: str | Path, runs: list[UncertaintyRun]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scenario",
        "x_real_m",
        "bias_m",
        "sigma_band_m",
        "total_frames",
        "observed_frames",
        "binary_false_inside",
        "binary_false_inside_rate",
        "band_false_inside",
        "band_false_inside_rate",
        "firm_decisions",
        "firm_decision_rate",
        "band_coverage_count",
        "empirical_band_coverage",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            m = run.metrics
            writer.writerow(
                {
                    "scenario": run.scenario.name,
                    "x_real_m": f"{run.scenario.x_real_m:.6f}",
                    "bias_m": f"{run.scenario.bias_m:.6f}",
                    "sigma_band_m": f"{run.sigma_band_m:.6f}",
                    "total_frames": m.total_frames,
                    "observed_frames": m.observed_frames,
                    "binary_false_inside": m.binary_false_inside,
                    "binary_false_inside_rate": f"{m.binary_false_inside / m.observed_frames:.6f}",
                    "band_false_inside": m.band_false_inside,
                    "band_false_inside_rate": f"{m.band_false_inside / m.observed_frames:.6f}",
                    "firm_decisions": m.firm_decisions,
                    "firm_decision_rate": f"{m.firm_decision_rate:.6f}",
                    "band_coverage_count": m.band_coverage_count,
                    "empirical_band_coverage": f"{m.empirical_band_coverage:.6f}",
                }
            )
