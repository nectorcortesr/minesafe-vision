"""Synchronized Event scene, reference, and temporal-alert timeline viewer."""

from __future__ import annotations

import cv2
import numpy as np

from minesafe.evaluation.temporal_events import AlertEvent, PolicyResult
from minesafe.replay.event_fixture import EventConfig, EventReplayFixture, build_rule_input


class TemporalEventViewer:
    WIDTH = 1400
    HEIGHT = 820

    def render(
        self,
        frame_index: int,
        config: EventConfig,
        scene: EventReplayFixture,
        results: dict[int, PolicyResult],
        selected: tuple[int, AlertEvent] | None = None,
        live_mode: bool = False,
        active_n: int | None = None,
        reload_error: str | None = None,
        time_base_s: float = 0.0,
    ) -> np.ndarray:
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (28, 32, 35), dtype=np.uint8)
        title = "Configuration | LIVE CONFIGURATION REPLAY" if live_mode else "Event | ZONE ALERTS AS TEMPORAL EVENTS"
        controls = "SPACE pause  N step  L reload config and reset  R restart active N  Q quit" if live_mode else "SPACE pause  N step  A select alert  V seek evidence  R replay  Q quit"
        cv2.putText(canvas, title, (25, 36), cv2.FONT_HERSHEY_DUPLEX, 0.82, (235, 240, 233), 2, cv2.LINE_AA)
        cv2.putText(canvas, "SIMULATION  |  60 frames at 20 fps  |  annotations and state input are separate", (27, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (173, 187, 185), 1, cv2.LINE_AA)
        video_time_s = time_base_s + frame_index / config.fps
        cv2.putText(canvas, f"FRAME {frame_index:02d}/59  |  t={video_time_s:.2f}s  |  {controls}", (27, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (198, 205, 201), 1, cv2.LINE_AA)

        scene_frame = scene.render(frame_index)
        canvas[118:478, 25:665] = scene_frame
        cv2.rectangle(canvas, (24, 117), (665, 479), (91, 103, 102), 1)

        panel_x, panel_y = 690, 118
        cv2.rectangle(canvas, (panel_x, panel_y), (self.WIDTH - 25, 479), (40, 45, 48), 1)
        cv2.putText(canvas, "CURRENT EVIDENCE", (panel_x + 18, panel_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.55, (225, 231, 224), 1, cv2.LINE_AA)
        ref_state = scene.reference_states[frame_index].value
        input_state = build_rule_input(config)[frame_index].value
        cv2.putText(canvas, f"Reference annotation: {ref_state}", (panel_x + 18, panel_y + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (104, 204, 221) if ref_state == "INSIDE" else (159, 169, 172), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Rule input state: {input_state}", (panel_x + 18, panel_y + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (242, 211, 127) if input_state == "INSIDE" else (161, 171, 171), 1, cv2.LINE_AA)
        for row_index, n in enumerate(sorted(results)):
            result = results[n]
            timeline = result.timeline[frame_index]
            y = panel_y + 145 + row_index * 28
            line = f"N={n}: alert_active={str(timeline.alert_active).lower()}  first_indication={str(timeline.first_indication).lower()}  confirmation={str(timeline.confirmation).lower()}"
            color = (235, 112, 87) if timeline.alert_active else (180, 192, 187)
            cv2.putText(canvas, line, (panel_x + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"TP/FP/FN {len(result.matches)}/{len(result.false_positive_alert_ids)}/{len(result.missed_reference_ids)}  |  P {result.precision:.0%}  R {result.recall:.0%}", (panel_x + 48, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (145, 158, 154), 1, cv2.LINE_AA)
        if live_mode:
            selected_text = f"ACTIVE N={active_n}; each valid reload resets the clip and temporal rule at frame 0"
        elif selected is None:
            selected_text = "Selected evidence: none (A cycles alert events; V seeks to its first indication)"
        else:
            n, event = selected
            selected_text = (
                f"Selected N={n} {event.alert_id}: first indication f{event.first_indication_frame}, "
                f"confirmed f{event.confirmation_frame}, alert [{event.start_frame},{event.end_frame})"
            )
        cv2.putText(canvas, selected_text, (panel_x + 18, 454), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (238, 207, 128), 1, cv2.LINE_AA)
        if reload_error:
            cv2.putText(canvas, f"RELOAD REJECTED: {reload_error[:76]}", (panel_x + 18, 473), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 105, 245), 1, cv2.LINE_AA)

        cv2.putText(canvas, "FRAME-SYNCHRONIZED EVENT TIMELINE", (26, 516), cv2.FONT_HERSHEY_DUPLEX, 0.53, (218, 225, 219), 1, cv2.LINE_AA)
        chart_left, chart_right = 170, self.WIDTH - 42
        chart_top, lane_height = 540, 54
        scale = (chart_right - chart_left) / config.frames
        def x_at(frame: float) -> int:
            return chart_left + int(round(frame * scale))

        rows = [("REFERENCE", 0)] + [(f"ALERT N={n}", n) for n in sorted(results)]
        selected_key = None if selected is None else (selected[0], selected[1].alert_id)
        for lane_index, (label, policy_n) in enumerate(rows):
            y0 = chart_top + lane_index * lane_height
            y_mid = y0 + 25
            cv2.putText(canvas, label, (29, y_mid + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (195, 204, 198), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (chart_left, y0), (chart_right, y0 + 42), (38, 42, 45), -1)
            cv2.line(canvas, (chart_left, y_mid), (chart_right, y_mid), (75, 81, 82), 1, cv2.LINE_AA)
            if policy_n == 0:
                for event in config.references:
                    cv2.rectangle(canvas, (x_at(event.start_frame), y0 + 12), (x_at(event.end_frame), y0 + 37), (101, 179, 193), -1)
                    cv2.putText(canvas, event.event_id, (x_at(event.start_frame) + 3, y0 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (20, 36, 40), 1, cv2.LINE_AA)
                for interval in config.not_observed:
                    cv2.rectangle(canvas, (x_at(interval.start_frame), y0 + 8), (x_at(interval.end_frame), y0 + 40), (115, 119, 120), -1)
                    cv2.putText(canvas, "NOT OBSERVED", (x_at(interval.start_frame) + 3, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (236, 238, 235), 1, cv2.LINE_AA)
            else:
                result = results[policy_n]
                matched_ids = {match.alert_id for match in result.matches}
                for alert in result.alerts:
                    color = (82, 169, 113) if alert.alert_id in matched_ids else (75, 85, 222)
                    cv2.rectangle(canvas, (x_at(alert.start_frame), y0 + 12), (x_at(alert.end_frame), y0 + 37), color, -1)
                    cv2.putText(canvas, alert.alert_id, (x_at(alert.start_frame) + 3, y0 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (242, 241, 226), 1, cv2.LINE_AA)
                    if selected_key == (policy_n, alert.alert_id):
                        cv2.rectangle(canvas, (x_at(alert.start_frame) - 2, y0 + 9), (x_at(alert.end_frame) + 2, y0 + 40), (245, 220, 123), 2)
                    cv2.circle(canvas, (x_at(alert.first_indication_frame), y0 + 8), 4, (238, 201, 100), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (x_at(alert.confirmation_frame), y0 + 40), 4, (244, 245, 234), -1, cv2.LINE_AA)
                for indication in result.indications:
                    if indication.confirmation_frame is None:
                        cv2.drawMarker(canvas, (x_at(indication.first_indication_frame), y_mid), (0, 190, 245), cv2.MARKER_TRIANGLE_UP, 8, 1, cv2.LINE_AA)
            if x_at(frame_index) >= chart_left:
                cv2.line(canvas, (x_at(frame_index), y0), (x_at(frame_index), y0 + 42), (233, 237, 232), 1, cv2.LINE_AA)

        axis_y = chart_top + len(rows) * lane_height + 3
        for frame in (0, 10, 20, 30, 40, 50, 59):
            px = x_at(frame)
            cv2.line(canvas, (px, axis_y - 3), (px, axis_y + 4), (146, 155, 151), 1)
            cv2.putText(canvas, f"{frame/config.fps:.1f}s", (px - 13, axis_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (150, 160, 155), 1, cv2.LINE_AA)
        cv2.putText(canvas, "yellow marker = first indication  |  white marker = alert confirmation  |  red = unmatched alert  |  green = matched", (28, self.HEIGHT - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (161, 173, 168), 1, cv2.LINE_AA)
        return canvas

