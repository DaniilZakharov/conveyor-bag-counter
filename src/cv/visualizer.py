"""Frame annotation: bounding boxes, track trails, counting line, HUD and anomaly banner."""

from typing import Any

import cv2
import numpy as np
from cv2.typing import MatLike as Image

from src.cv.base import Track

Color = tuple[int, int, int]

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE: Color = (255, 255, 255)
# BGR palette
_PRIMARY: Color = (255, 180, 0)
_SUCCESS: Color = (80, 220, 100)
_DANGER: Color = (60, 60, 255)
_LINE: Color = (255, 200, 0)
_HUD_BG: Color = (20, 24, 30)
_STATE_BADGES: dict[str, tuple[str, Color]] = {
    "FORWARD": ("DIR: >> FWD", (80, 240, 120)),
    "REVERSE": ("DIR: << REV", (60, 60, 255)),
}
_IDLE_BADGE: tuple[str, Color] = ("DIR: || IDLE", (0, 200, 255))


def _text(
    img: Image, text: str, org: tuple[int, int], scale: float, color: Color, thickness: int = 1
) -> None:
    cv2.putText(img, text, org, _FONT, scale, color, thickness, cv2.LINE_AA)


class VideoVisualizer:
    """Renders overlays, HUD, track trails and anomaly alerts on video frames."""

    def __init__(
        self,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        enable_track_trails: bool = True,
    ) -> None:
        self.line_start = line_start
        self.line_end = line_end
        self.enable_track_trails = enable_track_trails

    def draw_frame(
        self,
        frame: Image,
        tracks: list[Track],
        total_count: int,
        active_anomalies: list[dict[str, Any]],
        frame_idx: int,
        fps: float,
        timestamp_sec: float,
        recently_counted_ids: list[int] | None = None,
        seq_id_map: dict[int, int] | None = None,
        current_truck_id: int = 1,
        conveyor_state: str = "FORWARD",
    ) -> Image:
        """Return an annotated copy of ``frame``."""
        img = frame.copy()
        h, w, _ = img.shape
        id_map = seq_id_map or {}
        flash = bool(recently_counted_ids)

        line_color = _SUCCESS if flash else _LINE
        cv2.line(img, self.line_start, self.line_end, line_color, 3 if flash else 2, cv2.LINE_AA)
        for pt in (self.line_start, self.line_end):
            cv2.circle(img, pt, 5, line_color, -1, cv2.LINE_AA)

        anomaly_track_ids = {a.get("track_id") for a in active_anomalies}
        for track in tracks:
            color = _SUCCESS if track.is_counted else _PRIMARY
            if track.track_id in anomaly_track_ids:
                color = _DANGER
            if self.enable_track_trails and len(track.history) > 1:
                pts = np.array(track.history, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)

            x1, y1, x2, y2 = track.xyxy_int
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            c = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
            for a, b in (((x1, y1), (x1 + c, y1)), ((x1, y1), (x1, y1 + c))):
                cv2.line(img, a, b, _WHITE, 2)
            for a, b in (((x2, y2), (x2 - c, y2)), ((x2, y2), (x2, y2 - c))):
                cv2.line(img, a, b, _WHITE, 2)

            tag = " [COUNTED]" if track.is_counted else ""
            label = (
                f"Bag #{id_map.get(track.track_id, track.track_id)} ({track.confidence:.2f}){tag}"
            )
            (tw, th), _ = cv2.getTextSize(label, _FONT, 0.45, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 8, max(th + 6, y1)), color, -1)
            _text(img, label, (x1 + 4, max(th + 2, y1 - 3)), 0.45, (10, 10, 10))

        self._draw_hud(
            img, w, total_count, len(tracks), fps, timestamp_sec, current_truck_id, conveyor_state
        )
        if active_anomalies:
            self._draw_anomaly_banner(img, active_anomalies[-1], h, w)
        return img

    def _draw_hud(
        self,
        img: Image,
        width: int,
        total_count: int,
        on_belt: int,
        fps: float,
        timestamp_sec: float,
        truck_id: int,
        conveyor_state: str,
    ) -> None:
        scale = max(0.55, min(2.0, width / 640.0))
        hud_h = max(28, int(round(42 * scale)))
        roi = img[:hud_h, :]
        hud_bg = np.full_like(roi, _HUD_BG)
        cv2.addWeighted(hud_bg, 0.75, roi, 0.25, 0, roi)
        cv2.line(img, (0, hud_h), (width, hud_h), (60, 70, 85), 1)

        state_text, state_color = _STATE_BADGES.get(conveyor_state, _IDLE_BADGE)
        mm, ss = int(timestamp_sec // 60), int(timestamp_sec % 60)
        y_text = int(round(hud_h * 0.67))
        bold = max(1, int(round(2 * scale)))
        regular = max(1, int(round(scale)))
        items: list[tuple[str, float, float, Color, int]] = [
            (f"TRUCK #{truck_id}", 0.015, 0.50 * scale, (255, 200, 80), bold),
            (f"LOADED: {total_count}", 0.195, 0.55 * scale, (80, 240, 120), bold),
            (f"Belt: {on_belt}", 0.405, 0.45 * scale, (220, 220, 220), regular),
            (state_text, 0.540, 0.45 * scale, state_color, regular),
            (f"{mm:02d}:{ss:02d}", 0.735, 0.45 * scale, (180, 190, 205), regular),
            (f"{fps:.0f} FPS", 0.865, 0.45 * scale, (56, 189, 248), regular),
        ]
        for text, x_frac, fscale, color, thick in items:
            _text(img, text, (int(round(width * x_frac)), y_text), fscale, color, thick)

    def _draw_anomaly_banner(
        self, img: Image, anomaly: dict[str, Any], height: int, width: int
    ) -> None:
        scale = max(0.55, min(2.0, width / 640.0))
        pad = max(8, int(round(10 * scale)))
        banner_h = max(26, int(round(35 * scale)))
        top_left = (pad, max(0, height - pad - banner_h))
        bottom_right = (max(pad + 1, width - pad), max(1, height - pad))
        x1, y1 = top_left
        x2, y2 = bottom_right
        roi = img[y1:y2, x1:x2]
        if roi.size > 0:
            banner_bg = np.full_like(roi, (20, 20, 180))
            cv2.addWeighted(banner_bg, 0.85, roi, 0.15, 0, roi)
        cv2.rectangle(img, top_left, bottom_right, _DANGER, 1)
        desc = anomaly.get("description", "Anomaly Detected")
        text_y = top_left[1] + int(round(banner_h * 0.65))
        _text(
            img,
            f"! ALERT: {desc}",
            (pad * 2, text_y),
            0.48 * scale,
            _WHITE,
            max(1, int(round(scale))),
        )
