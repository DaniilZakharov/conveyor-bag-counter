"""Base contracts, dataclasses, and abstract interfaces for CV pipeline."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Detection:
    """Represents a single object bounding box detection."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "bag"

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Return (x1, y1, x2, y2)."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def xyxy_int(self) -> tuple[int, int, int, int]:
        """Return integer bounding box."""
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    @property
    def center(self) -> tuple[float, float]:
        """Return (cx, cy) center of bounding box."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        """Return width."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Return height."""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Return bounding box area in pixels."""
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        """Return width to height ratio."""
        return self.width / max(1.0, self.height)


@dataclass(slots=True)
class DetectionBatch:
    """Batch of detections for a single frame."""

    frame_idx: int
    timestamp_sec: float
    detections: list[Detection] = field(default_factory=list)


@dataclass(slots=True)
class Track:
    """Represents an object track maintained over time."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "bag"
    age: int = 1  # Total frames observed
    time_since_update: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)  # Centroid history
    is_counted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        """Current track centroid."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def xyxy_int(self) -> tuple[int, int, int, int]:
        """Return integer bounding box."""
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    @property
    def area(self) -> float:
        """Return track area."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def velocity_vector(self) -> tuple[float, float]:
        """Calculate smoothed velocity vector (dx, dy) using exponential weighting.

        Uses up to the last 6 centroid history points with exponentially decaying
        weights so that recent motion dominates but single noisy frames cannot
        suddenly flip the perceived direction.  Falls back to a simple diff when
        history is short.
        """
        if len(self.history) < 2:
            return (0.0, 0.0)

        # Concatenate stored history with the current center
        all_pts = list(self.history) + [self.center]
        # Use up to last 7 points → up to 6 consecutive diffs
        window = all_pts[max(0, len(all_pts) - 7) :]

        if len(window) < 2:
            return (0.0, 0.0)

        # Exponential weights: most recent pair gets highest weight
        total_dx = 0.0
        total_dy = 0.0
        total_w = 0.0
        alpha = 2.0  # base of exponential
        n_diffs = len(window) - 1
        for i in range(n_diffs):
            w = alpha**i  # older diffs get lower weight
            dx = window[i + 1][0] - window[i][0]
            dy = window[i + 1][1] - window[i][1]
            total_dx += w * dx
            total_dy += w * dy
            total_w += w

        if total_w < 1e-9:
            return (0.0, 0.0)

        return (total_dx / total_w, total_dy / total_w)


class BaseDetector(ABC):
    """Abstract interface for object detection models."""

    @abstractmethod
    def load_model(self) -> None:
        """Load and warm up model weights."""
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> DetectionBatch:
        """Perform object detection on a single frame."""
        pass


class BaseTracker(ABC):
    """Abstract interface for object tracking algorithms."""

    @abstractmethod
    def update(self, detections: list[Detection], frame_shape: tuple[int, int]) -> list[Track]:
        """Update tracker state with new frame detections and return active tracks."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal tracker state."""
        pass


class BaseCounter(ABC):
    """Abstract interface for line-crossing counting."""

    @abstractmethod
    def update(
        self, tracks: list[Track], frame_idx: int, timestamp: float
    ) -> tuple[int, list[int]]:
        """Update counter with active tracks. Return (total_count, newly_counted_track_ids)."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset counter state."""
        pass


class BaseAnomalyDetector(ABC):
    """Strategy interface for anomaly detection algorithms."""

    @abstractmethod
    def name(self) -> str:
        """Return human-readable anomaly strategy name."""
        pass

    @abstractmethod
    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: np.ndarray,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Evaluate frame state for anomalies. Return list of AnomalyEvent dictionaries."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal strategy state."""
        pass
