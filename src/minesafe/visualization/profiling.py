"""Visual report and frame-by-frame replay for Profiling profiling results."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from minesafe.evaluation.profiling import TIMED_COLUMNS


class ProfilingViewer:
    WIDTH = 1340
    HEIGHT = 720

    def render_comparison(
        self,
        frame_index: int,
        base_frame: np.ndarray,
        cached_frame: np.ndarray,
        base_row: dict,
        cached_row: dict,
        base_summary: dict,
        cached_summary: dict,
        cache_prepare_ms: float,
        composition_reduction: float,
        fault_injected: bool = False,
    ) -> np.ndarray:
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (27, 31, 34), dtype=np.uint8)
        cv2.putText(canvas, "Profiling | LATENCY AND STATIC-OVERLAY PROFILING", (22, 34), cv2.FONT_HERSHEY_DUPLEX, 0.78, (236, 241, 233), 2, cv2.LINE_AA)
        descriptor = f"CPU  |  640x360  |  20 fps  |  Event fixture, N=2  |  frame {frame_index:02d} / t={base_row['timestamp_s']} s"
        cv2.putText(canvas, descriptor, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (174, 187, 184), 1, cv2.LINE_AA)
        if fault_injected:
            cv2.putText(canvas, "INJECTED 60 ms PAUSE", (1055, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (87, 100, 246), 1, cv2.LINE_AA)
        cv2.putText(canvas, "BASE | redraw grid + polygon", (23, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (193, 201, 194), 1, cv2.LINE_AA)
        cv2.putText(canvas, "CACHE | reuse prepared geometry", (682, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (193, 201, 194), 1, cv2.LINE_AA)
        canvas[91:451, 20:660] = base_frame
        canvas[91:451, 680:1320] = cached_frame
        cv2.rectangle(canvas, (19, 90), (660, 452), (85, 98, 96), 1)
        cv2.rectangle(canvas, (679, 90), (1320, 452), (85, 98, 96), 1)
        cv2.line(canvas, (20, 466), (1320, 466), (65, 72, 74), 1)
        self._draw_mode_stats(canvas, 24, 492, "BASE", base_row, base_summary, (174, 195, 238))
        self._draw_mode_stats(canvas, 682, 492, "CACHE", cached_row, cached_summary, (148, 220, 166))
        cv2.putText(canvas, f"fixed-layer cache build: {cache_prepare_ms:.3f} ms  |  median(batch p95 composition) reduction: {composition_reduction:.1%}", (24, 690), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (232, 208, 142), 1, cv2.LINE_AA)
        return canvas

    def render_fault_frame(self, frame: np.ndarray, row: dict, budget_ms: float, confirmations: list[str]) -> np.ndarray:
        canvas = np.full((600, 1000, 3), (27, 31, 34), dtype=np.uint8)
        cv2.putText(canvas, "Profiling | INJECTED COMPUTE DELAY", (24, 34), cv2.FONT_HERSHEY_DUPLEX, 0.7, (238, 241, 234), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"frame {row['frame']} | video t={row['timestamp_s']} s | budget {budget_ms:.0f} ms", (25, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (183, 192, 186), 1, cv2.LINE_AA)
        canvas[80:440, 20:660] = frame
        cv2.rectangle(canvas, (19, 79), (660, 441), (91, 101, 98), 1)
        x, y = 686, 104
        cv2.putText(canvas, "MEASURED FROM FRAME READY", (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.49, (228, 235, 227), 1, cv2.LINE_AA)
        fields = [
            ("perception", "perception_ms"),
            ("rule", "rule_ms"),
            ("decision", "decision_ms"),
            ("composition", "composition_ms"),
            ("image ready", "image_ready_ms"),
        ]
        for index, (label, field) in enumerate(fields):
            value = float(row[field])
            color = (87, 100, 246) if value > budget_ms else (201, 211, 204)
            cv2.putText(canvas, f"{label:<13} {value:8.3f} ms", (x, y + 34 + 32 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"injected pause {row['injected_delay_ms']} ms in perception adapter", (x, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (238, 207, 137), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"over budget: {row['over_budget']}", (x, 337), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (87, 100, 246) if row["over_budget"] else (130, 214, 145), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"N=2 confirmation video times: {', '.join(confirmations)}", (24, 484), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (231, 215, 158), 1, cv2.LINE_AA)
        cv2.putText(canvas, "The injected wall-clock delay does not advance the replay timestamp.", (24, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (184, 192, 188), 1, cv2.LINE_AA)
        cv2.putText(canvas, "SIMULATION | Event state fixture; no detector inference", (24, 563), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (153, 168, 164), 1, cv2.LINE_AA)
        return canvas

    def _draw_mode_stats(self, image: np.ndarray, x: int, y: int, label: str, row: dict, summary: dict, color: tuple[int, int, int]) -> None:
        cv2.putText(image, f"{label} | this frame", (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(image, f"perception {row['perception_ms']:.3f} ms   rule {row['rule_ms']:.3f} ms   decision {row['decision_ms']:.3f} ms", (x, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (211, 218, 212), 1, cv2.LINE_AA)
        cv2.putText(image, f"composition {row['composition_ms']:.3f} ms   image ready {row['image_ready_ms']:.3f} ms   >50 ms {summary['over_budget_frames']}/{summary['samples']}", (x, y + 47), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (211, 218, 212), 1, cv2.LINE_AA)
        cv2.putText(image, "all measured frames: p50 / p95 (ms)", (x, y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (163, 174, 171), 1, cv2.LINE_AA)
        lines = [
            ("perception", "perception_ms"),
            ("rule", "rule_ms"),
            ("decision", "decision_ms"),
            ("composition", "composition_ms"),
            ("image ready", "image_ready_ms"),
        ]
        for index, (name, field) in enumerate(lines):
            yp = y + 101 + index * 23
            cv2.putText(image, f"{name:<13} {summary[field + '_p50']:.3f} / {summary[field + '_p95']:.3f}", (x, yp), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (193, 203, 197), 1, cv2.LINE_AA)


def play_video(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open Profiling replay video: {path}")
    window = "MineSafe Vision | Profiling Profiled Replay"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    paused = False
    frame = None
    try:
        while True:
            if not paused:
                ok, frame = capture.read()
                if not ok:
                    break
            if frame is not None:
                cv2.imshow(window, frame)
            key = cv2.waitKey(0 if paused else 25) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("n") and paused:
                ok, frame = capture.read()
                if not ok:
                    break
            elif key == ord("r"):
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                paused = False
                frame = None
    finally:
        capture.release()
        cv2.destroyWindow(window)

