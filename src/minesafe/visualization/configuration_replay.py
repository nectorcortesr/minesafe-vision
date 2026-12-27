"""Configuration live viewer wrapper and headless A/B/A comparison plot."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from minesafe.replay.event_fixture import EventConfig, EventReplayFixture
from minesafe.visualization.temporal_events import TemporalEventViewer


class ConfigurationReplayViewer:
    WIDTH = 1380
    HEIGHT = 700

    def render(self, source_config: EventConfig, run_records: list[dict], invalid_reload: dict) -> np.ndarray:
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (28, 32, 35), dtype=np.uint8)
        cv2.putText(canvas, "Configuration | CONFIG RELOAD AND REPRODUCIBLE REPLAY", (24, 36), cv2.FONT_HERSHEY_DUPLEX, 0.76, (237, 240, 233), 2, cv2.LINE_AA)
        cv2.putText(canvas, "SIMULATION | same Event clip and timestamps | valid reloads restart at frame 0", (26, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (176, 188, 184), 1, cv2.LINE_AA)
        image = EventReplayFixture(source_config).render(33)
        canvas[84:444, 24:664] = image
        cv2.rectangle(canvas, (23, 83), (665, 445), (88, 99, 97), 1)
        x, y = 690, 112
        cv2.putText(canvas, "EXECUTION RECORDS", (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.51, (226, 231, 224), 1, cv2.LINE_AA)
        for i, record in enumerate(run_records):
            times = ", ".join(f"f{event['confirmation_frame']}={event['confirmation_time_s']:.2f}s" for event in record["matched_events"])
            cv2.putText(canvas, f"{record['label']} | N={record['confirmation_frames']} | confirms {times or 'none'}", (x, y + 35 + 33 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (221, 213, 167) if record['confirmation_frames'] == 2 else (183, 197, 228), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"TP/FP/FN {record['tp']}/{record['fp']}/{record['fn']} | config snapshot: {record['effective_config_path']}", (x + 8, y + 53 + 33 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (158, 170, 167), 1, cv2.LINE_AA)
        invalid_y = 315
        cv2.putText(canvas, f"N=0 reload rejected: active N={invalid_reload['active_n_after']} retained", (x, invalid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (93, 108, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "N=2 comparison A vs A repeated: same confirmation frames and video times", (x, invalid_y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (126, 213, 147), 1, cv2.LINE_AA)

        chart_left, chart_right = 190, self.WIDTH - 32
        chart_top, lane_height = 486, 43
        scale = (chart_right - chart_left) / source_config.frames
        def x_at(frame: float) -> int:
            return chart_left + int(round(frame * scale))
        labels = ["REFERENCE", "A | N=2", "B | N=3", "A REPEAT | N=2"]
        for lane, label in enumerate(labels):
            y0 = chart_top + lane * lane_height
            cv2.putText(canvas, label, (26, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (190, 200, 195), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (chart_left, y0), (chart_right, y0 + 33), (39, 44, 46), -1)
            if lane == 0:
                for event in source_config.references:
                    color = (102, 180, 193)
                    cv2.rectangle(canvas, (x_at(event.start_frame), y0 + 7), (x_at(event.end_frame), y0 + 28), color, -1)
                    cv2.putText(canvas, "long" if "long" in event.event_id else "brief", (x_at(event.start_frame) + 2, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (20, 34, 38), 1, cv2.LINE_AA)
                continue
            record = run_records[lane - 1]
            for event in record["events"]:
                start = int(event["start_frame"])
                end = int(event["end_frame_exclusive"])
                matched = event["row_type"] == "ALERT_MATCH"
                color = (86, 171, 112) if matched else (75, 83, 220)
                cv2.rectangle(canvas, (x_at(start), y0 + 7), (x_at(end), y0 + 28), color, -1)
                cv2.putText(canvas, event["alert_id"], (x_at(start) + 2, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.27, (245, 242, 229), 1, cv2.LINE_AA)
                cv2.drawMarker(canvas, (x_at(int(event["confirmation_frame"])), y0 + 4), (238, 205, 123), cv2.MARKER_TILTED_CROSS, 7, 1, cv2.LINE_AA)
            if record["missed_reference_ids"]:
                for reference in source_config.references:
                    if reference.event_id in record["missed_reference_ids"]:
                        cv2.drawMarker(canvas, (x_at(reference.start_frame), y0 + 17), (70, 81, 244), cv2.MARKER_TILTED_CROSS, 11, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Confirmation markers use video frame time; N=0 validation does not mutate the active session.", (25, self.HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (162, 174, 169), 1, cv2.LINE_AA)
        return canvas


def show_live_session(
    session,
    scene: EventReplayFixture,
    on_new_run: Callable[[], None] | None = None,
    title: str = "MineSafe Vision | Configuration Live Replay",
) -> None:
    visualizer = TemporalEventViewer()
    window = title
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    paused = False
    try:
        while True:
            frame = session.frame_index
            cv2.imshow(
                window,
                visualizer.render(
                    frame,
                    session.event_config,
                    scene,
                    session.results,
                    live_mode=True,
                    active_n=session.active_n,
                    reload_error=session.last_error,
                    time_base_s=session.settings.time_base_s,
                ),
            )
            key = cv2.waitKey(0 if paused else max(1, int(round(1000 / session.settings.fps)))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("n") and paused:
                session.set_frame(min(session.frame_index + 1, session.settings.frames - 1))
            elif key == ord("l"):
                if session.reload_from_file(session.config_path) and on_new_run is not None:
                    on_new_run()
            elif key == ord("r"):
                session.restart()
                if on_new_run is not None:
                    on_new_run()
            elif not paused:
                session.set_frame((session.frame_index + 1) % session.settings.frames)
    finally:
        cv2.destroyWindow(window)

