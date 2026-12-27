"""OpenCV uncertainty visualization for synchronized Uncertainty scenarios."""

from __future__ import annotations

import cv2
import numpy as np

from minesafe.evaluation.uncertainty_metrics import UncertaintyRun
from minesafe.evaluation.zone_states import ZoneState


class UncertaintyViewer:
    WIDTH = 1500
    HEIGHT = 1010
    COLORS = {
        ZoneState.INSIDE: (55, 75, 235),
        ZoneState.OUTSIDE: (82, 190, 88),
        ZoneState.UNCERTAIN: (0, 190, 245),
        ZoneState.NOT_OBSERVED: (135, 135, 135),
    }

    def render(self, runs: list[UncertaintyRun], frame_index: int, fps: int) -> np.ndarray:
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (27, 31, 35), dtype=np.uint8)
        cv2.putText(canvas, "Uncertainty | GROUND-POSITION UNCERTAINTY", (30, 38), cv2.FONT_HERSHEY_DUPLEX, 0.85, (236, 241, 235), 2, cv2.LINE_AA)
        cv2.putText(canvas, "SIMULATION  |  synthetic measurements; evaluator reference shown separately", (31, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (180, 192, 194), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"FRAME {frame_index:03d}/{len(runs[0].frames)-1:03d}  |  VIDEO TIME {frame_index/fps:.2f} s  |  SPACE pause  N step  R reload  Q quit", (31, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (199, 206, 203), 1, cv2.LINE_AA)
        margin_x, gap = 30, 18
        panel_width = (self.WIDTH - 2 * margin_x - 2 * gap) // 3
        for index, run in enumerate(runs):
            x0 = margin_x + index * (panel_width + gap)
            self._render_scenario(canvas, run, frame_index, x0, panel_width)
        return canvas

    def _render_scenario(self, image: np.ndarray, run: UncertaintyRun, frame_index: int, x0: int, width: int) -> None:
        row = run.frames[frame_index]
        y0 = 120
        cv2.rectangle(image, (x0, y0), (x0 + width, self.HEIGHT - 20), (44, 49, 53), 1)
        cv2.putText(image, run.scenario.name.upper(), (x0 + 14, y0 + 28), cv2.FONT_HERSHEY_DUPLEX, 0.63, (236, 239, 230), 1, cv2.LINE_AA)
        cv2.putText(image, f"X real {run.scenario.x_real_m:+.3f} m  |  bias {run.scenario.bias_m:+.3f} m", (x0 + 14, y0 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (155, 203, 154), 1, cv2.LINE_AA)
        observed = row.measurement.x_observed_m
        cv2.putText(image, "X measured: NOT_OBSERVED" if observed is None else f"X measured: {observed:+.3f} m", (x0 + 14, y0 + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (231, 211, 157), 1, cv2.LINE_AA)
        cv2.putText(image, f"Binary: {row.binary_state.value}", (x0 + 14, y0 + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.43, self.COLORS[row.binary_state], 1, cv2.LINE_AA)
        cv2.putText(image, f"Band: {row.band_state.value}  (sigma={run.sigma_band_m:.3f} m)", (x0 + 14, y0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.43, self.COLORS[row.band_state], 1, cv2.LINE_AA)

        axis_left, axis_right = x0 + 30, x0 + width - 24
        axis_y = y0 + 205
        xmin, xmax = -0.55, 0.70
        def map_x(value: float) -> int:
            return int(round(axis_left + (value - xmin) / (xmax - xmin) * (axis_right - axis_left)))
        cv2.line(image, (axis_left, axis_y), (axis_right, axis_y), (145, 151, 151), 1, cv2.LINE_AA)
        zero_x = map_x(0.0)
        cv2.line(image, (zero_x, axis_y - 36), (zero_x, axis_y + 36), (63, 105, 246), 2, cv2.LINE_AA)
        cv2.putText(image, "EXCLUSION EDGE X=0", (max(axis_left, zero_x - 74), axis_y - 43), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (100, 137, 247), 1, cv2.LINE_AA)
        for tick in (-0.5, -0.25, 0.0, 0.25, 0.5):
            px = map_x(tick)
            cv2.line(image, (px, axis_y - 5), (px, axis_y + 6), (165, 169, 166), 1)
            cv2.putText(image, f"{tick:+.2f}", (px - 22, axis_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (167, 175, 170), 1, cv2.LINE_AA)
        if row.band_lower_m is not None and row.band_upper_m is not None:
            color = self.COLORS[row.band_state]
            cv2.line(image, (map_x(row.band_lower_m), axis_y - 12), (map_x(row.band_upper_m), axis_y - 12), color, 5, cv2.LINE_AA)
            cv2.circle(image, (map_x(row.measurement.x_real_m), axis_y + 12), 7, (83, 214, 120), -1, cv2.LINE_AA)
            cv2.circle(image, (map_x(observed), axis_y - 12), 5, (242, 228, 164), -1, cv2.LINE_AA)  # type: ignore[arg-type]
            cv2.putText(image, f"band [{row.band_lower_m:+.3f}, {row.band_upper_m:+.3f}] m", (x0 + 14, y0 + 262), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color, 1, cv2.LINE_AA)
        else:
            cv2.circle(image, (map_x(row.measurement.x_real_m), axis_y), 7, (83, 214, 120), -1, cv2.LINE_AA)
            cv2.putText(image, "No measurement; reference remains evaluator-only", (x0 + 14, y0 + 262), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 177, 178), 1, cv2.LINE_AA)
        cv2.putText(image, "green = simulator truth  |  yellow = measurement  |  colored bar = 1.96 sigma band", (x0 + 14, y0 + 289), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (176, 184, 183), 1, cv2.LINE_AA)

        # Per-frame trace: interval color is the band decision; truth and
        # measured position remain distinct signals throughout the replay.
        plot_top, plot_bottom = y0 + 335, self.HEIGHT - 72
        cv2.rectangle(image, (x0 + 14, plot_top), (x0 + width - 14, plot_bottom), (35, 39, 42), -1)
        trace_left, trace_right = x0 + 34, x0 + width - 26
        def trace_x(frame: int) -> int:
            return trace_left + int(round(frame * (trace_right - trace_left) / max(1, len(run.frames) - 1)))
        def trace_y(value: float) -> int:
            clipped = min(0.65, max(-0.55, value))
            return plot_bottom - int(round((clipped + 0.55) / 1.20 * (plot_bottom - plot_top)))
        zero_y = trace_y(0.0)
        cv2.line(image, (trace_left, zero_y), (trace_right, zero_y), (75, 88, 158), 1, cv2.LINE_AA)
        truth_points = [(trace_x(i), trace_y(f.measurement.x_real_m)) for i, f in enumerate(run.frames)]
        cv2.polylines(image, [np.asarray(truth_points, dtype=np.int32)], False, (77, 193, 102), 2, cv2.LINE_AA)
        for i, item in enumerate(run.frames):
            if item.band_lower_m is None or item.band_upper_m is None:
                continue
            x = trace_x(i)
            color = self.COLORS[item.band_state]
            cv2.line(image, (x, trace_y(item.band_lower_m)), (x, trace_y(item.band_upper_m)), color, 1, cv2.LINE_AA)
            if item.measurement.x_observed_m is not None:
                cv2.circle(image, (x, trace_y(item.measurement.x_observed_m)), 1, (246, 226, 166), -1)
        current_x = trace_x(frame_index)
        cv2.line(image, (current_x, plot_top), (current_x, plot_bottom), (238, 239, 235), 1, cv2.LINE_AA)
        cv2.putText(image, "X (m)", (x0 + 18, plot_top - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (183, 188, 182), 1, cv2.LINE_AA)
        cv2.putText(image, "0", (trace_left - 18, zero_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (134, 151, 217), 1, cv2.LINE_AA)
        cv2.putText(image, "0", (trace_left - 3, plot_bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.27, (171, 179, 175), 1, cv2.LINE_AA)
        cv2.putText(image, str(len(run.frames) - 1), (trace_right - 10, plot_bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.27, (171, 179, 175), 1, cv2.LINE_AA)
        cv2.putText(image, f"band coverage {run.metrics.band_coverage_count}/{run.metrics.observed_frames}  |  firm {run.metrics.firm_decisions}/{run.metrics.observed_frames}", (x0 + 14, self.HEIGHT - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (190, 200, 195), 1, cv2.LINE_AA)

