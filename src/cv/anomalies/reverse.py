"""Reverse motion anomaly detector strategy."""

import math
from typing import Any

import numpy as np

from src.cv.anomalies.base import (
    AnomalyEvent,
    AnomalySeverity,
    AnomalyType,
    find_stale_track_ids,
)
from src.cv.base import BaseAnomalyDetector, Detection, Frame, Track

_REF_DIAG = math.hypot(640.0, 360.0)


class ReverseMotionAnomalyDetector(BaseAnomalyDetector):
    """Detects objects moving in the opposite direction of expected conveyor flow."""

    def __init__(
        self,
        expected_dx: float = 1.0,
        expected_dy: float = -1.0,
        angle_threshold_deg: float = 120.0,
        min_displacement_px: float = 8.0,
    ) -> None:
        self.expected_vector = np.array([expected_dx, expected_dy], dtype=np.float32)
        self.expected_unit = self._normalize(expected_dx, expected_dy)
        self.angle_threshold_deg = angle_threshold_deg
        self._base_min_displacement = min_displacement_px
        self.min_displacement = min_displacement_px
        self.reported_tracks: set[int] = set()
        self._last_seen_frame: dict[int, int] = {}

    @staticmethod
    def _normalize(dx: float, dy: float) -> Any:
        vec = np.array([dx, dy], dtype=np.float32)
        norm_val = float(np.linalg.norm(vec))
        return vec / float(max(1e-6, norm_val))

    def set_expected_direction(self, expected_dx: float, expected_dy: float) -> None:
        """Align expected forward vector with the active counting line normal."""
        self.expected_vector = np.array([expected_dx, expected_dy], dtype=np.float32)
        self.expected_unit = self._normalize(expected_dx, expected_dy)

    def configure(self, frame_shape: tuple[int, int] | None = None) -> None:
        """Scale per-frame velocity gate proportionally to video resolution."""
        if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
            dist_scale = math.hypot(float(frame_shape[1]), float(frame_shape[0])) / _REF_DIAG
            self.min_displacement = self._base_min_displacement * dist_scale

    def name(self) -> str:
        return "Reverse Motion Detector"

    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: Frame,
        conveyor_state: str = "FORWARD",
        axis_calibrated: bool = True,
        alive_track_ids: set[int] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        active_ids = {t.track_id for t in tracks}
        stale_ids = find_stale_track_ids(
            self.reported_tracks, active_ids, frame_idx, self._last_seen_frame, alive_track_ids
        )
        self.reported_tracks.difference_update(stale_ids)

        # Skip when the whole conveyor is running in reverse or flow axis is still warming up.
        if conveyor_state == "REVERSE" or not axis_calibrated:
            return []

        events: list[dict[str, Any]] = []

        for track in tracks:
            if track.age < 8 or track.track_id in self.reported_tracks or len(track.history) < 2:
                continue

            # Net displacement over the last ~6 frames suppresses single-frame bbox jitter
            start_pt = track.history[-6] if len(track.history) >= 6 else track.history[0]
            curr_x, curr_y = track.center
            dx = curr_x - start_pt[0]
            dy = curr_y - start_pt[1]
            disp = math.hypot(dx, dy)
            if disp < self.min_displacement:
                continue

            track_unit = np.array([dx, dy], dtype=np.float32) / disp
            dot = np.clip(np.dot(self.expected_unit, track_unit), -1.0, 1.0)
            angle_deg = math.degrees(math.acos(dot))

            if angle_deg >= self.angle_threshold_deg:
                self.reported_tracks.add(track.track_id)
                event = AnomalyEvent(
                    type=AnomalyType.REVERSE_MOTION,
                    severity=AnomalySeverity.WARNING,
                    timestamp_sec=round(timestamp, 2),
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                    bbox=track.xyxy_int,
                    description=f"Reverse motion: Track #{track.track_id} moving opposite to conveyor flow ({angle_deg:.0f}° deviation)",
                    metrics={
                        "angle_deg": round(angle_deg, 1),
                        "displacement_dx": round(dx, 2),
                        "displacement_dy": round(dy, 2),
                    },
                )
                events.append(event.model_dump())

        return events

    def reset(self) -> None:
        self.reported_tracks.clear()
        self._last_seen_frame.clear()
