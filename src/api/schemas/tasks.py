"""Pydantic contracts for task creation, status, and responses."""

from enum import Enum

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    """Execution status of video analysis task."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaskResponse(BaseModel):
    """Detailed response model for a single task."""

    id: str
    filename: str
    status: TaskStatus
    progress_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    current_frame: int = Field(default=0, ge=0)
    total_frames: int = Field(default=0, ge=0)
    fps: float = Field(default=0.0, ge=0.0)
    bag_count: int = Field(default=0, ge=0)
    anomalies_count: int = Field(default=0, ge=0)
    error_message: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None
    download_url: str | None = None


class TaskListItem(BaseModel):
    """Summary item in task listing."""

    id: str
    filename: str
    status: TaskStatus
    progress_percent: float
    bag_count: int
    anomalies_count: int
    created_at: str
    completed_at: str | None = None


class TaskProgress(BaseModel):
    """Real-time task progress snapshot."""

    task_id: str
    status: TaskStatus
    progress_percent: float
    current_frame: int
    total_frames: int
    fps: float
    bag_count: int
    anomalies_count: int
