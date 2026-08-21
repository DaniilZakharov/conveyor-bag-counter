"""Baseline statistical calibrator with warm-up buffer for adaptive anomaly thresholds."""

import numpy as np

from src.cv.base import Track


class AnomalyBaselineCalibrator:
    """Accumulates confirmed bag track observations to compute adaptive geometric baselines."""

    def __init__(self, warmup_count: int = 10, min_observations: int = 5) -> None:
        self.warmup_count = warmup_count
        self.min_observations = min_observations
        self.observed_areas: list[float] = []
        self.observed_aspect_ratios: list[float] = []
        self._is_calibrated: bool = False
        self.median_area: float = 12000.0  # Default initial prior for 640x360
        self.median_aspect_ratio: float = 1.35  # Default initial prior

    @property
    def is_calibrated(self) -> bool:
        """Return True if warm-up period is finished and baseline is established."""
        return self._is_calibrated

    def update(self, tracks: list[Track]) -> None:
        """Record mature tracks (age >= 5) to calibrate typical bag geometry."""
        for track in tracks:
            if track.age >= self.min_observations:
                self.observed_areas.append(track.area)
                w = max(1.0, track.x2 - track.x1)
                h = max(1.0, track.y2 - track.y1)
                self.observed_aspect_ratios.append(w / h)

        if len(self.observed_areas) >= self.warmup_count and not self._is_calibrated:
            self.median_area = float(np.median(self.observed_areas))
            self.median_aspect_ratio = float(np.median(self.observed_aspect_ratios))
            self._is_calibrated = True

    def reset(self) -> None:
        """Reset calibrator history."""
        self.observed_areas.clear()
        self.observed_aspect_ratios.clear()
        self._is_calibrated = False
        self.median_area = 12000.0
        self.median_aspect_ratio = 1.35
