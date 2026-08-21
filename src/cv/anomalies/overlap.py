"""Bag overlap / double-bag anomaly detector strategy."""

from typing import Any

import numpy as np

from src.cv.anomalies.base import AnomalyEvent, AnomalySeverity, AnomalyType
from src.cv.anomalies.baseline import AnomalyBaselineCalibrator
from src.cv.base import BaseAnomalyDetector, Detection, Track


class BagOverlapAnomalyDetector(BaseAnomalyDetector):
    """Detects multi-bag overlap or clumped bags when area or aspect ratio exceeds normal baseline."""

    def __init__(
        self,
        calibrator: AnomalyBaselineCalibrator,
        area_ratio_threshold: float = 1.75,
        min_track_age: int = 5,
    ) -> None:
        self.calibrator = calibrator
        self.area_ratio_threshold = area_ratio_threshold
        self.min_track_age = min_track_age
        self.reported_tracks: set[int] = set()

    def name(self) -> str:
        return "Bag Overlap Detector"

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
        self.reported_tracks.intersection_update(active_ids)

        median_area = self.calibrator.median_area

        for track in tracks:
            if track.age < self.min_track_age or track.track_id in self.reported_tracks:
                continue

            current_area = track.area
            ratio = current_area / max(100.0, median_area)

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
                        "median_area": round(median_area, 1),
                        "ratio": round(ratio, 2),
                    },
                )
                events.append(event.model_dump())

        return events

    def reset(self) -> None:
        self.reported_tracks.clear()
