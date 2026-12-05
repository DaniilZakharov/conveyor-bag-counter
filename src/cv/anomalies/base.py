"""Anomaly types, severity levels, and Pydantic AnomalyEvent model."""

from collections.abc import Iterable
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def find_stale_track_ids(
    tracked_ids: Iterable[int],
    active_ids: set[int],
    frame_idx: int,
    last_seen: dict[int, int],
    alive_track_ids: set[int] | None = None,
    max_missing_frames: int = 30,
) -> set[int]:
    """Identify track IDs safe to prune without evicting temporarily missed detections.

    When ``alive_track_ids`` is supplied by the tracker, tracks remain retained while
    still alive in the tracker buffer (including coasting frames). Otherwise, a grace
    window of ``max_missing_frames`` prevents 1-frame detection flickers from causing
    duplicate alerts.
    """
    for tid in active_ids:
        last_seen[tid] = frame_idx

    if alive_track_ids is not None:
        keep = alive_track_ids | active_ids
        stale = {tid for tid in tracked_ids if tid not in keep}
        for tid in list(last_seen):
            if tid not in keep:
                del last_seen[tid]
        return stale

    stale = {
        tid
        for tid in tracked_ids
        if tid not in active_ids
        and (frame_idx - last_seen.get(tid, frame_idx)) > max_missing_frames
    }
    for tid in stale:
        last_seen.pop(tid, None)
    return stale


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
