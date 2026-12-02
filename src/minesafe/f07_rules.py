"""Simple zone decisions over a measured lateral coordinate in meters."""

from __future__ import annotations

from enum import Enum
import math


class ZoneState(str, Enum):
    INSIDE = "INSIDE"
    OUTSIDE = "OUTSIDE"
    UNCERTAIN = "UNCERTAIN"
    NOT_OBSERVED = "NOT_OBSERVED"


BOUNDARY_M = 0.0
_NUMERIC_TOLERANCE_M = 1e-12


def classify_binary(x_observed_m: float | None) -> ZoneState:
    if x_observed_m is None:
        return ZoneState.NOT_OBSERVED
    return ZoneState.INSIDE if x_observed_m <= BOUNDARY_M else ZoneState.OUTSIDE


def classify_band(
    x_observed_m: float | None,
    sigma_band_m: float,
    confidence_multiplier: float = 1.96,
) -> tuple[ZoneState, float | None, float | None]:
    """Classify only if the full symmetric interval is on one side of X=0.

    A band touching X=0 from the inside counts as INSIDE. A band whose lower
    endpoint touches zero still spans the boundary and remains UNCERTAIN.
    """
    if sigma_band_m < 0 or confidence_multiplier <= 0:
        raise ValueError("sigma_band_m must be non-negative and multiplier positive")
    if x_observed_m is None:
        return ZoneState.NOT_OBSERVED, None, None
    half_width = confidence_multiplier * sigma_band_m
    lower = x_observed_m - half_width
    upper = x_observed_m + half_width
    touches_from_inside = math.isclose(upper, BOUNDARY_M, abs_tol=_NUMERIC_TOLERANCE_M)
    if upper < BOUNDARY_M or touches_from_inside:
        state = ZoneState.INSIDE
    elif lower > BOUNDARY_M:
        state = ZoneState.OUTSIDE
    else:
        state = ZoneState.UNCERTAIN
    return state, lower, upper
