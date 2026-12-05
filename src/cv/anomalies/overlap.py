"""Bag overlap / double-bag anomaly detector strategy."""

from typing import Any

from src.cv.anomalies.base import (
    AnomalyEvent,
    AnomalySeverity,
    AnomalyType,
    find_stale_track_ids,
)
from src.cv.anomalies.baseline import AnomalyBaselineCalibrator
from src.cv.base import BaseAnomalyDetector, Detection, Frame, Track


class BagOverlapAnomalyDetector(BaseAnomalyDetector):
    """Detects multi-bag overlap or clumped bags when area or aspect ratio exceeds normal baseline."""

    def __init__(
        self,
        calibrator: AnomalyBaselineCalibrator,
        area_ratio_threshold: float = 1.75,
        min_track_age: int = 5,
        zone_y_min: float = 145.0,
        zone_y_max: float = 285.0,
    ) -> None:
        self.calibrator = calibrator
        self.area_ratio_threshold = area_ratio_threshold
        self.min_track_age = min_track_age
        self.zone_y_min = zone_y_min
        self.zone_y_max = zone_y_max
        self._zone_y_min_ratio = zone_y_min / 360.0
        self._zone_y_max_ratio = zone_y_max / 360.0
        self.reported_tracks: set[int] = set()
        self._last_seen_frame: dict[int, int] = {}

    def name(self) -> str:
        return "Bag Overlap Detector"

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
        stale_ids = find_stale_track_ids(
            self.reported_tracks, active_ids, frame_idx, self._last_seen_frame, alive_track_ids
        )
        self.reported_tracks.difference_update(stale_ids)

        if not self.calibrator.is_calibrated:
            return events

        frame_h = float(frame.shape[0]) if frame.shape[0] > 0 else 360.0
        y_min = frame_h * self._zone_y_min_ratio
        y_max = frame_h * self._zone_y_max_ratio

        for track in tracks:
            if track.age < self.min_track_age or track.track_id in self.reported_tracks:
                continue
            cy = track.center[1]
            if not (y_min <= cy <= y_max):
                continue

            expected_area = self.calibrator.expected_area_at(cy)
            current_area = track.area
            ratio = current_area / max(100.0, expected_area)

            # Check if area is abnormally large (two overlapping bags)
            if ratio >= self.area_ratio_threshold:
                self.reported_tracks.add(track.track_id)
                event = AnomalyEvent(
                    type=AnomalyType.BAG_OVERLAP,
                    severity=AnomalySeverity.WARNING,
                    timestamp_sec=round(timestamp, 2),
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                    bbox=track.xyxy_int,
                    description=f"Overlapping/Multi-bag detected: Track #{track.track_id} area is {ratio:.1f}x of baseline median",
                    metrics={
                        "track_area": round(current_area, 1),
                        "median_area": round(expected_area, 1),
                        "ratio": round(ratio, 2),
                    },
                )
                events.append(event.model_dump())

        return events

    def reset(self) -> None:
        self.reported_tracks.clear()
        self._last_seen_frame.clear()
