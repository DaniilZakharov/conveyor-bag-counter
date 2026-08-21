"""Pydantic contracts for anomaly reports and analytical summaries."""

from typing import Any

from pydantic import BaseModel, Field

from src.cv.anomalies.base import AnomalySeverity, AnomalyType


class AnomalyResponse(BaseModel):
    """Single anomaly record returned via API."""

    id: int | None = None
    task_id: str
    type: AnomalyType
    severity: AnomalySeverity
    timestamp_sec: float
    frame_idx: int
    track_id: int | None = None
    bbox: tuple[int, int, int, int] | None = None
    description: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


class AnomalyAnalyticsSummary(BaseModel):
    """Aggregated analytics breakdown for a processed video task."""

    task_id: str
    total_bags_counted: int
    total_anomalies: int
    anomalies_by_type: dict[str, int]
    anomalies_by_severity: dict[str, int]
    average_fps: float
    total_frames: int
    duration_sec: float
    truck_batches: list[dict[str, Any]] = Field(default_factory=list)
    anomalies: list[AnomalyResponse]
