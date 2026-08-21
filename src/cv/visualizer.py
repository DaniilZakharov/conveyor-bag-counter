"""High-quality visualizer for bounding boxes, tracks, counting line, and HUD telemetry."""

import cv2
import numpy as np

from src.cv.base import Track


class VideoVisualizer:
    """Renders professional overlays, HUD, track trails, and anomaly alerts on video frames."""

    def __init__(
        self,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        enable_track_trails: bool = True,
    ) -> None:
        self.line_start = line_start
        self.line_end = line_end
        self.enable_track_trails = enable_track_trails

        # Colors (BGR)
        self.color_primary = (255, 180, 0)  # Cyan/Electric Blue
        self.color_success = (80, 220, 100)  # Vibrant Green (Counted)
        self.color_warning = (0, 165, 255)  # Orange
        self.color_danger = (60, 60, 255)  # Red (Anomaly)
        self.color_line = (255, 200, 0)  # Line color
        self.color_hud_bg = (20, 24, 30)  # Dark slate HUD

    def draw_frame(
        self,
        frame: np.ndarray,
        tracks: list[Track],
        total_count: int,
        active_anomalies: list[dict[str, object]],
        frame_idx: int,
        fps: float,
        timestamp_sec: float,
        recently_counted_ids: list[int] | None = None,
        seq_id_map: dict[int, int] | None = None,
        current_truck_id: int = 1,
        conveyor_state: str = "FORWARD",
    ) -> np.ndarray:
        """Annotate frame with bounding boxes, sequential IDs, trails, counting line, and HUD."""
        annotated = frame.copy()
        h, w, _ = annotated.shape
        counted_set = set(recently_counted_ids or [])
        id_map = seq_id_map or {}

        # 1. Draw Counting Line
        line_color = self.color_success if counted_set else self.color_line
        thickness = 3 if counted_set else 2
        cv2.line(annotated, self.line_start, self.line_end, line_color, thickness, cv2.LINE_AA)

        # Draw line endpoints
        cv2.circle(annotated, self.line_start, 5, line_color, -1, cv2.LINE_AA)
        cv2.circle(annotated, self.line_end, 5, line_color, -1, cv2.LINE_AA)

        # 2. Draw Track Tails and Bounding Boxes
        for track in tracks:
            color = self.color_success if track.is_counted else self.color_primary

            # Check if this track is implicated in an active anomaly
            is_anomaly_track = any(a.get("track_id") == track.track_id for a in active_anomalies)
            if is_anomaly_track:
                color = self.color_danger

            # Draw trajectory trail
            if self.enable_track_trails and len(track.history) > 1:
                pts = np.array(track.history, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    annotated, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA
                )

            # Draw Bounding Box
            x1, y1, x2, y2 = track.xyxy_int
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # Corner accents
            c_len = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
            cv2.line(annotated, (x1, y1), (x1 + c_len, y1), (255, 255, 255), 2)
            cv2.line(annotated, (x1, y1), (x1, y1 + c_len), (255, 255, 255), 2)
            cv2.line(annotated, (x2, y2), (x2 - c_len, y2), (255, 255, 255), 2)
            cv2.line(annotated, (x2, y2), (x2, y2 - c_len), (255, 255, 255), 2)

            # Label badge with sequential monotonic bag index
            seq_num = id_map.get(track.track_id, track.track_id)
            status_tag = " [COUNTED]" if track.is_counted else ""
            label = f"Bag #{seq_num} ({track.confidence:.2f}){status_tag}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)

            cv2.rectangle(
                annotated,
                (x1, max(0, y1 - th - 6)),
                (x1 + tw + 8, max(th + 6, y1)),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, max(th + 2, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (10, 10, 10),
                1,
                cv2.LINE_AA,
            )

        # 3. Draw Top Telemetry HUD
        self._draw_hud(
            annotated,
            total_count,
            len(tracks),
            active_anomalies,
            fps,
            timestamp_sec,
            current_truck_id,
            conveyor_state,
            w,
        )

        # 4. Draw Anomaly Alert Banner if any active
        if active_anomalies:
            self._draw_anomaly_banner(annotated, active_anomalies[-1], h, w)

        return annotated

    def _draw_hud(
        self,
        img: np.ndarray,
        total_count: int,
        active_tracks_count: int,
        anomalies: list[dict[str, object]],
        fps: float,
        timestamp_sec: float,
        truck_id: int,
        conveyor_state: str,
        width: int,
    ) -> None:
        """Render top glassmorphic HUD bar."""
        # Top background bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (width, 42), self.color_hud_bg, -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.line(img, (0, 42), (width, 42), (60, 70, 85), 1)

        # Truck batch badge
        truck_text = f"TRUCK #{truck_id}"
        cv2.putText(
            img,
            truck_text,
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 200, 80),
            2,
            cv2.LINE_AA,
        )

        # Total Bags Counter (Large Green)
        count_text = f"LOADED: {total_count}"
        cv2.putText(
            img,
            count_text,
            (125, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 240, 120),
            2,
            cv2.LINE_AA,
        )

        # Active on belt
        active_text = f"Belt: {active_tracks_count}"
        cv2.putText(
            img,
            active_text,
            (260, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        # Conveyor Motion State Badge
        if conveyor_state == "FORWARD":
            st_text = "DIR: >> FWD"
            st_color = (80, 240, 120)  # Green
        elif conveyor_state == "REVERSE":
            st_text = "DIR: << REV"
            st_color = (60, 60, 255)  # Red
        else:
            st_text = "DIR: || IDLE"
            st_color = (0, 200, 255)  # Amber

        cv2.putText(
            img,
            st_text,
            (345, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            st_color,
            1,
            cv2.LINE_AA,
        )

        # Time
        time_text = f"{int(timestamp_sec // 60):02d}:{int(timestamp_sec % 60):02d}"
        cv2.putText(
            img,
            time_text,
            (470, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 190, 205),
            1,
            cv2.LINE_AA,
        )

        # FPS
        fps_text = f"{fps:.0f} FPS"
        cv2.putText(
            img, fps_text, (555, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA
        )

    def _draw_anomaly_banner(
        self,
        img: np.ndarray,
        latest_anomaly: dict[str, object],
        height: int,
        width: int,
    ) -> None:
        """Render bottom anomaly alert banner."""
        desc = str(latest_anomaly.get("description", "Anomaly Detected"))
        overlay = img.copy()
        cv2.rectangle(overlay, (10, height - 45), (width - 10, height - 10), (20, 20, 180), -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
        cv2.rectangle(img, (10, height - 45), (width - 10, height - 10), self.color_danger, 1)

        alert_text = f"! ALERT: {desc}"
        cv2.putText(
            img,
            alert_text,
            (20, height - 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Class-level compatibility alias
    annotate_frame = draw_frame
