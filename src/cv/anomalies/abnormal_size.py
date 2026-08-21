"""Abnormal size (torn bag or debris) anomaly detector strategy."""

from typing import Any

import numpy as np

from src.cv.anomalies.base import AnomalyEvent, AnomalySeverity, AnomalyType
from src.cv.anomalies.baseline import AnomalyBaselineCalibrator
from src.cv.base import BaseAnomalyDetector, Detection, Track


class AbnormalSizeAnomalyDetector(BaseAnomalyDetector):
    """Detects torn bags, fragmented objects, or foreign debris (abnormally small bounding boxes)."""

    def __init__(
        self,
        calibrator: AnomalyBaselineCalibrator,
        min_size_ratio: float = 0.35,
        min_track_age: int = 5,
    ) -> None:
        self.calibrator = calibrator
        self.min_size_ratio = min_size_ratio
        self.min_track_age = min_track_age
        self.reported_tracks: set[int] = set()

    def name(self) -> str:
        return "Abnormal Size Detector"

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

            # Check if area is abnormally small (torn / fragment)
            if ratio <= self.min_size_ratio:
                self.reported_tracks.add(track.track_id)
                event = AnomalyEvent(
                    type=AnomalyType.ABNORMAL_SIZE,
                    severity=AnomalySeverity.INFO,
                    timestamp_sec=round(timestamp, 2),
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                    bbox=track.xyxy_int,
                    description=f"Abnormal size: Track #{track.track_id} is {ratio:.2f}x of baseline (possible torn bag or debris)",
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
