"""Reverse motion anomaly detector strategy."""

import math
from typing import Any

import numpy as np

from src.cv.anomalies.base import AnomalyEvent, AnomalySeverity, AnomalyType
from src.cv.base import BaseAnomalyDetector, Detection, Track


class ReverseMotionAnomalyDetector(BaseAnomalyDetector):
    """Detects objects moving in the opposite direction of expected conveyor flow."""

    def __init__(
        self,
        expected_dx: float = 1.0,
        expected_dy: float = -1.0,
        angle_threshold_deg: float = 120.0,
        min_displacement_px: float = 30.0,
    ) -> None:
        self.expected_vector = np.array([expected_dx, expected_dy], dtype=np.float32)
        norm_val = float(np.linalg.norm(self.expected_vector))
        self.expected_unit = self.expected_vector / float(max(1e-6, norm_val))
        self.angle_threshold_deg = angle_threshold_deg
        self.min_displacement = min_displacement_px
        self.reported_tracks: set[int] = set()

    def name(self) -> str:
        return "Reverse Motion Detector"

    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: np.ndarray,
        conveyor_state: str = "FORWARD",
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        # When the whole conveyor is running in reverse, reverse motion is expected
        # behaviour, not an anomaly — skip detection entirely.
        if conveyor_state == "REVERSE":
            return []

        events: list[dict[str, Any]] = []
        active_ids = {t.track_id for t in tracks}
        self.reported_tracks.intersection_update(active_ids)

        for track in tracks:
            if track.age < 8 or track.track_id in self.reported_tracks:
                continue

            dx, dy = track.velocity_vector
            disp = math.hypot(dx, dy)
            if disp < self.min_displacement:
                continue

            track_unit = np.array([dx, dy], dtype=np.float32) / disp
            # Dot product to calculate angle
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
                        "velocity_dx": round(dx, 1),
                        "velocity_dy": round(dy, 1),
                    },
                )
                events.append(event.model_dump())

        return events

    def reset(self) -> None:
        self.reported_tracks.clear()
