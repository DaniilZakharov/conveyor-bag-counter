"""Anomaly types, severity levels, and Pydantic AnomalyEvent model."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AnomalyType(str, Enum):
    """Enumeration of recognized conveyor anomaly types."""

    CONVEYOR_JAM = "conveyor_jam"  # Conveyor stopped / jammed
    BAG_OVERLAP = "bag_overlap"  # Bags stuck together / double bag
    REVERSE_MOTION = "reverse_motion"  # Movement opposite to conveyor direction
    ABNORMAL_SIZE = "abnormal_size"  # Torn bag or foreign debris
    CONFIDENCE_DIP = "confidence_dip"  # Low detector confidence on active track
    VIDEO_SOURCE_ISSUE = "video_source_issue"  # Camera freeze or black frame


class AnomalySeverity(str, Enum):
    """Severity classification for anomalies."""

    INFO = "info"  # Logging / minor variation
    WARNING = "warning"  # Needs attention (e.g. low confidence, speed fluctuation)
    CRITICAL = "critical"  # Severe event (conveyor jam, video loss, double overlap)


class AnomalyEvent(BaseModel):
    """Pydantic model representing a detected anomaly event."""

    type: AnomalyType
    severity: AnomalySeverity
    timestamp_sec: float
    frame_idx: int
    track_id: int | None = None
    bbox: tuple[int, int, int, int] | None = None
    description: str
    metrics: dict[str, Any] = Field(default_factory=dict)
