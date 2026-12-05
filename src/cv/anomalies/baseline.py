"""Baseline statistical calibrator with warm-up buffer for adaptive anomaly thresholds."""

import numpy as np

from src.cv.base import Track

_REF_WIDTH = 640.0
_REF_HEIGHT = 360.0
_REF_AREA = _REF_WIDTH * _REF_HEIGHT


class AnomalyBaselineCalibrator:
    """Accumulates confirmed bag track observations to compute adaptive geometric baselines."""

    def __init__(
        self,
        warmup_count: int = 10,
        min_observations: int = 5,
        zone_y_min: float = 145.0,
        zone_y_max: float = 285.0,
        min_area_px: float = 2500.0,
    ) -> None:
        self.warmup_count = warmup_count
        self.min_observations = min_observations
        self._zone_y_min_ratio = zone_y_min / _REF_HEIGHT
        self._zone_y_max_ratio = zone_y_max / _REF_HEIGHT
        self._base_min_area_px = min_area_px
        self._area_scale = 1.0
        self.zone_y_min = zone_y_min
        self.zone_y_max = zone_y_max
        self.min_area_px = min_area_px
        self._default_median_area = 12000.0
        self._min_expected_area = 2000.0
        self.observed_areas: list[float] = []
        self.observed_cys: list[float] = []
        self.observed_aspect_ratios: list[float] = []
        self._seen_track_samples: dict[int, int] = {}
        self._is_calibrated: bool = False
        self.median_area: float = self._default_median_area
        self.median_aspect_ratio: float = 1.35  # Default initial prior
        self._area_slope: float | None = None
        self._area_intercept: float | None = None

    def configure_frame_size(self, height: int, width: int) -> None:
        """Scale calibration zone and area priors to the active video resolution."""
        if height <= 0 or width <= 0:
            return
        self.zone_y_min = float(height) * self._zone_y_min_ratio
        self.zone_y_max = float(height) * self._zone_y_max_ratio
        self._area_scale = (float(height) * float(width)) / _REF_AREA
        self.min_area_px = self._base_min_area_px * self._area_scale
        self._default_median_area = 12000.0 * self._area_scale
        self._min_expected_area = 2000.0 * self._area_scale
        if not self._is_calibrated:
            self.median_area = self._default_median_area

    @property
    def is_calibrated(self) -> bool:
        """Return True if warm-up period is finished and baseline is established."""
        return self._is_calibrated

    def expected_area_at(self, cy: float) -> float:
        """Return perspective-adjusted expected bag area at vertical coordinate cy."""
        if self._area_slope is not None and self._area_intercept is not None:
            predicted = self._area_slope * cy + self._area_intercept
            return float(max(self._min_expected_area, predicted))
        return self.median_area

    def update(self, tracks: list[Track]) -> None:
        """Record mature tracks across the mid-belt zone to calibrate perspective bag geometry."""
        if self._is_calibrated:
            return
        for track in tracks:
            if track.age < self.min_observations:
                continue
            cy = track.center[1]
            if not (self.zone_y_min <= cy <= self.zone_y_max):
                continue
            if track.area < self.min_area_px:
                continue

            # Sample up to 6 points per unique track across different y positions so the
            # perspective curve area(cy) sees both bottom (large) and upper (smaller) belt views.
            prev_samples = self._seen_track_samples.get(track.track_id, 0)
            if prev_samples >= 6:
                continue
            if prev_samples > 0 and track.age % 5 != 0:
                continue

            self._seen_track_samples[track.track_id] = prev_samples + 1
            self.observed_areas.append(track.area)
            self.observed_cys.append(cy)
            w = max(1.0, track.x2 - track.x1)
            h = max(1.0, track.y2 - track.y1)
            self.observed_aspect_ratios.append(w / h)

        unique_tracks = len(self._seen_track_samples)
        if unique_tracks >= self.warmup_count and not self._is_calibrated:
            self.median_area = float(np.median(self.observed_areas))
            self.median_aspect_ratio = float(np.median(self.observed_aspect_ratios))
            cys = np.asarray(self.observed_cys, dtype=np.float64)
            areas = np.asarray(self.observed_areas, dtype=np.float64)
            if len(cys) >= 4 and float(np.std(cys)) > 10.0:
                slope, intercept = np.polyfit(cys, areas, 1)
                if slope > 0.0:
                    self._area_slope = float(slope)
                    self._area_intercept = float(intercept)
            self._is_calibrated = True

    def reset(self) -> None:
        """Reset calibrator history."""
        self.observed_areas.clear()
        self.observed_cys.clear()
        self.observed_aspect_ratios.clear()
        self._seen_track_samples.clear()
        self._is_calibrated = False
        self.median_area = self._default_median_area
        self.median_aspect_ratio = 1.35
        self._area_slope = None
        self._area_intercept = None
