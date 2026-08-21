"""Conveyor jam and stoppage anomaly detector strategy."""

from typing import Any

import numpy as np

from src.cv.anomalies.base import AnomalyEvent, AnomalySeverity, AnomalyType
from src.cv.base import BaseAnomalyDetector, Detection, Track


class ConveyorJamAnomalyDetector(BaseAnomalyDetector):
    """Detects conveyor belt stoppages or jams based on stationary track velocity."""

    def __init__(
        self,
        jam_duration_sec: float = 3.0,
        speed_threshold_px_per_sec: float = 3.0,
        fps: float = 25.0,
    ) -> None:
        self.jam_duration_sec = jam_duration_sec
        self.speed_threshold = speed_threshold_px_per_sec
        self.fps = fps
        # Map track_id -> frames stationary
        self.stationary_frames: dict[int, int] = {}
        self.reported_jams: set[int] = set()

    def name(self) -> str:
        return "Conveyor Jam Detector"

    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: np.ndarray,
        **kwargs: object,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        active_ids = {t.track_id for t in tracks}

        # Clean up stale track IDs
        for tid in list(self.stationary_frames.keys()):
            if tid not in active_ids:
                del self.stationary_frames[tid]
                self.reported_jams.discard(tid)

        jam_threshold_frames = int(self.jam_duration_sec * self.fps)

        for track in tracks:
            if track.age < 5:
                continue

            # Compute displacement over recent history
            dx, dy = track.velocity_vector
            # Speed in pixels per frame
            frame_speed = np.hypot(dx, dy) / max(1, min(4, len(track.history)))
            speed_px_sec = frame_speed * self.fps

            if speed_px_sec < self.speed_threshold:
                self.stationary_frames[track.track_id] = (
                    self.stationary_frames.get(track.track_id, 0) + 1
                )
            else:
                # Moving again -> reset counter
                self.stationary_frames[track.track_id] = max(
                    0, self.stationary_frames.get(track.track_id, 0) - 2
                )
                self.reported_jams.discard(track.track_id)

            if (
                self.stationary_frames.get(track.track_id, 0) >= jam_threshold_frames
                and track.track_id not in self.reported_jams
            ):
                self.reported_jams.add(track.track_id)
                event = AnomalyEvent(
                    type=AnomalyType.CONVEYOR_JAM,
                    severity=AnomalySeverity.CRITICAL,
                    timestamp_sec=round(timestamp, 2),
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                    bbox=track.xyxy_int,
                    description=f"Conveyor jam / stoppage: Bag #{track.track_id} stationary for >= {self.jam_duration_sec:.1f}s",
                    metrics={
                        "speed_px_sec": round(speed_px_sec, 2),
                        "stationary_sec": round(
                            self.stationary_frames[track.track_id] / self.fps, 1
                        ),
                    },
                )
                events.append(event.model_dump())

        return events

    def reset(self) -> None:
        self.stationary_frames.clear()
        self.reported_jams.clear()
