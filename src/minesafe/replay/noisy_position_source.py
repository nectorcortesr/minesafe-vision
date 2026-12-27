"""Deterministic ground-position measurements for the Uncertainty uncertainty lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class UncertaintyScenario:
    name: str
    x_real_m: float
    bias_m: float
    seed: int


@dataclass(frozen=True)
class UncertaintyConfig:
    frames: int
    fps: int
    noise_sigma_m: float
    sigma_band_m: float
    confidence_multiplier: float
    comparison_frame: int
    missing_frame: int
    scenarios: dict[str, UncertaintyScenario]


@dataclass(frozen=True)
class MeasurementFrame:
    frame_index: int
    timestamp_s: float
    x_real_m: float
    x_observed_m: float | None


def load_uncertainty_config(path: str | Path) -> UncertaintyConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle) or {}
    replay = data.get("replay", {})
    measurement = data.get("measurement", {})
    uncertainty = data.get("uncertainty", {})
    demo = data.get("demo", {})
    scenarios = {
        name: UncertaintyScenario(
            name=name,
            x_real_m=float(raw["x_real_m"]),
            bias_m=float(raw["bias_m"]),
            seed=int(raw["seed"]),
        )
        for name, raw in data.get("scenarios", {}).items()
    }
    config = UncertaintyConfig(
        frames=int(replay.get("frames", 400)),
        fps=int(replay.get("fps", 20)),
        noise_sigma_m=float(measurement.get("noise_sigma_m", 0.10)),
        sigma_band_m=float(uncertainty.get("sigma_band_m", 0.10)),
        confidence_multiplier=float(uncertainty.get("confidence_multiplier", 1.96)),
        comparison_frame=int(demo.get("comparison_frame", 25)),
        missing_frame=int(demo.get("missing_frame", 200)),
        scenarios=scenarios,
    )
    if config.frames <= 0 or config.fps <= 0:
        raise ValueError("Uncertainty replay frames and fps must be positive")
    if config.noise_sigma_m < 0 or config.sigma_band_m < 0 or config.confidence_multiplier <= 0:
        raise ValueError("Uncertainty noise and band sigma must be non-negative; multiplier must be positive")
    if not 0 <= config.comparison_frame < config.frames or not 0 <= config.missing_frame < config.frames:
        raise ValueError("Uncertainty comparison and missing frames must be inside the replay")
    if set(scenarios) != {"near", "far", "biased"}:
        raise ValueError("Uncertainty config must define near, far, and biased scenarios")
    return config


def generate_measurements(
    scenario: UncertaintyScenario,
    frames: int,
    fps: int,
    noise_sigma_m: float,
    missing_frame: int | None = None,
) -> list[MeasurementFrame]:
    """Generate one seeded PCG64 sample per frame, separate from rule outputs."""
    if frames <= 0 or fps <= 0 or noise_sigma_m < 0:
        raise ValueError("frames/fps must be positive and noise sigma non-negative")
    rng = np.random.Generator(np.random.PCG64(scenario.seed))
    noise = rng.normal(0.0, noise_sigma_m, frames)
    result: list[MeasurementFrame] = []
    for index, sample in enumerate(noise):
        observed = scenario.x_real_m + scenario.bias_m + float(sample)
        if missing_frame == index:
            measured: float | None = None
        else:
            measured = observed
        result.append(
            MeasurementFrame(
                frame_index=index,
                timestamp_s=index / fps,
                x_real_m=scenario.x_real_m,
                x_observed_m=measured,
            )
        )
    return result
