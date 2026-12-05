"""Conveyor jam and stoppage anomaly detector strategy."""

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

_REF_WIDTH = 640.0
_REF_HEIGHT = 360.0
_REF_DIAG = math.hypot(_REF_WIDTH, _REF_HEIGHT)


class ConveyorJamAnomalyDetector(BaseAnomalyDetector):
    """Detects conveyor belt stoppages or jams based on stationary track velocity."""

    def __init__(
        self,
        jam_duration_sec: float = 3.0,
        speed_threshold_px_per_sec: float = 3.0,
        fps: float = 25.0,
        cooldown_sec: float = 15.0,
        unblock_distance_px: float = 15.0,
        min_area_px: float = 2000.0,
    ) -> None:
        self.jam_duration_sec = jam_duration_sec
        self._base_speed_threshold = speed_threshold_px_per_sec
        self.speed_threshold = speed_threshold_px_per_sec
        self.fps = fps
        self.cooldown_sec = cooldown_sec
        self._base_unblock_distance = unblock_distance_px
        self.unblock_distance_px = unblock_distance_px
        self._base_min_area = min_area_px
        self.min_area_px = min_area_px
        # Map track_id -> frames stationary
        self.stationary_frames: dict[int, int] = {}
        self.reported_jams: set[int] = set()
        self.jam_anchor_pos: dict[int, tuple[float, float]] = {}
        self.last_jam_report_time: dict[int, float] = {}
        self._last_seen_frame: dict[int, int] = {}

    def configure(
        self,
        fps: float | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> None:
        """Update FPS and scale pixel thresholds to the active video resolution."""
        if fps is not None and fps > 0.0:
            self.fps = fps
        if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
            h, w = float(frame_shape[0]), float(frame_shape[1])
            dist_scale = math.hypot(w, h) / _REF_DIAG
            area_scale = (h * w) / (_REF_HEIGHT * _REF_WIDTH)
            self.speed_threshold = self._base_speed_threshold * dist_scale
            self.unblock_distance_px = self._base_unblock_distance * dist_scale
            self.min_area_px = self._base_min_area * area_scale

    def name(self) -> str:
        return "Conveyor Jam Detector"

    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: Frame,
        alive_track_ids: set[int] | None = None,
        **kwargs: object,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        active_ids = {t.track_id for t in tracks}

        # Clean up permanently lost track IDs while keeping temporarily flickered tracks
        stale_ids = find_stale_track_ids(
            self.stationary_frames.keys(),
            active_ids,
            frame_idx,
            self._last_seen_frame,
            alive_track_ids,
        )
        for tid in stale_ids:
            self.stationary_frames.pop(tid, None)
            self.reported_jams.discard(tid)
            self.jam_anchor_pos.pop(tid, None)
            self.last_jam_report_time.pop(tid, None)

        jam_threshold_frames = max(1, int(round(self.jam_duration_sec * self.fps)))

        for track in tracks:
            if track.age < 5 or track.area < self.min_area_px:
                continue

            # track.velocity_vector is already per-frame displacement (px/frame)
            dx, dy = track.velocity_vector
            frame_speed = float(np.hypot(dx, dy))
            speed_px_sec = frame_speed * self.fps

            if speed_px_sec < self.speed_threshold:
                self.stationary_frames[track.track_id] = (
                    self.stationary_frames.get(track.track_id, 0) + 1
                )
            else:
                # Moving again -> decay stationary counter; clear reported lock only after real displacement
                self.stationary_frames[track.track_id] = max(
                    0, self.stationary_frames.get(track.track_id, 0) - 2
                )
                anchor = self.jam_anchor_pos.get(track.track_id)
                if anchor is not None:
                    moved_px = float(
                        np.hypot(track.center[0] - anchor[0], track.center[1] - anchor[1])
                    )
                    if moved_px >= self.unblock_distance_px:
                        self.reported_jams.discard(track.track_id)
                        self.jam_anchor_pos.pop(track.track_id, None)

            last_report = self.last_jam_report_time.get(track.track_id, -self.cooldown_sec - 1.0)
            if (
                self.stationary_frames.get(track.track_id, 0) >= jam_threshold_frames
                and track.track_id not in self.reported_jams
                and (timestamp - last_report) >= self.cooldown_sec
            ):
                self.reported_jams.add(track.track_id)
                self.jam_anchor_pos[track.track_id] = track.center
                self.last_jam_report_time[track.track_id] = timestamp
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
        self.jam_anchor_pos.clear()
        self.last_jam_report_time.clear()
        self._last_seen_frame.clear()
