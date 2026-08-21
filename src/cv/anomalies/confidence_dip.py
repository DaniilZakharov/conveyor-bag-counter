"""Confidence dip anomaly detector strategy for active learning sample mining."""

from typing import Any

import numpy as np

from src.cv.anomalies.base import AnomalyEvent, AnomalySeverity, AnomalyType
from src.cv.base import BaseAnomalyDetector, Detection, Track


class ConfidenceDipAnomalyDetector(BaseAnomalyDetector):
    """Flags detections on active tracks where model confidence drops significantly."""

    def __init__(self, confidence_dip_threshold: float = 0.30) -> None:
        self.confidence_dip_threshold = confidence_dip_threshold
        self.reported_tracks: set[int] = set()

    def name(self) -> str:
        return "Confidence Dip Detector"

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

        for track in tracks:
            if track.age < 5 or track.track_id in self.reported_tracks:
                continue

            if track.confidence < self.confidence_dip_threshold:
                self.reported_tracks.add(track.track_id)
                event = AnomalyEvent(
                    type=AnomalyType.CONFIDENCE_DIP,
                    severity=AnomalySeverity.INFO,
                    timestamp_sec=round(timestamp, 2),
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                    bbox=track.xyxy_int,
                    description=f"Model confidence dip ({track.confidence:.2f}) on Track #{track.track_id} (Active Learning candidate)",
                    metrics={"confidence": round(track.confidence, 3)},
                )
                events.append(event.model_dump())

        return events

    def reset(self) -> None:
        self.reported_tracks.clear()
