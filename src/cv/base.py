"""Base dataclasses and abstract interfaces for the CV pipeline."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from cv2.typing import MatLike

Frame: TypeAlias = MatLike


@dataclass(slots=True)
class Detection:
    """Single bounding-box detection."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "bag"

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(slots=True)
class DetectionBatch:
    """Detections for a single frame."""

    frame_idx: int
    timestamp_sec: float
    detections: list[Detection] = field(default_factory=list)


@dataclass(slots=True)
class Track:
    """Object track maintained over time."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    class_name: str = "bag"
    age: int = 1  # frames with a matched detection
    time_since_update: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)  # centroid history
    is_counted: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def xyxy_int(self) -> tuple[int, int, int, int]:
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def velocity_vector(self) -> tuple[float, float]:
        """Exponentially weighted (base 2) mean of the last 6 centroid steps.

        Recent motion dominates while a single noisy frame cannot flip the direction.
        """
        pts = list(self.history[-7:])
        if not pts or pts[-1] != self.center:
            pts.append(self.center)
        pts = pts[-7:]
        if len(pts) < 2:
            return (0.0, 0.0)
        weights = [2.0**i for i in range(len(pts) - 1)]
        steps = list(zip(weights, pts, pts[1:], strict=False))
        dx = sum(w * (b[0] - a[0]) for w, a, b in steps)
        dy = sum(w * (b[1] - a[1]) for w, a, b in steps)
        total = sum(weights)
        return (dx / total, dy / total)


class BaseDetector(ABC):
    @abstractmethod
    def load_model(self) -> None:
        """Load and warm up model weights."""

    @abstractmethod
    def detect(self, frame: Frame, frame_idx: int, timestamp: float) -> DetectionBatch:
        """Run detection on a single frame."""


class BaseTracker(ABC):
    @abstractmethod
    def update(self, detections: list[Detection], frame_shape: tuple[int, int]) -> list[Track]:
        """Update state with frame detections and return active tracks."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state."""


class BaseCounter(ABC):
    @abstractmethod
    def update(
        self, tracks: list[Track], frame_idx: int, timestamp: float
    ) -> tuple[int, list[int]]:
        """Return (total_count, newly_counted_track_ids)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset counter state."""


class BaseAnomalyDetector(ABC):
    """Strategy interface for anomaly detection algorithms."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy name."""

    @abstractmethod
    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: Frame,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Return a list of serialized AnomalyEvent dicts for this frame."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal strategy state."""
