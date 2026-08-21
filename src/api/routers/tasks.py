"""FastAPI router for task submission, status polling, and video download."""

import logging
import uuid
from pathlib import Path
from typing import Any

import aiofiles
import cv2
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from config.settings import get_settings
from src.api.schemas.tasks import TaskListItem, TaskResponse, TaskStatus
from src.core.database import get_db
from src.core.task_queue import get_task_queue

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tasks", tags=["Tasks"])


@router.post(
    "/preview-frame",
    summary="Extract representative video keyframe for ROI line calibration",
)
async def extract_preview_frame(file: UploadFile = File(...)) -> Response:
    """Read first video keyframe using OpenCV and return high-quality JPEG image."""
    settings = get_settings()
    temp_path = settings.UPLOADS_DIR / f"preview_temp_{uuid.uuid4().hex[:8]}.mp4"
    try:
        async with aiofiles.open(temp_path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):
                await out_file.write(chunk)

        cap = cv2.VideoCapture(str(temp_path))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_f = min(25, max(0, total_f // 4)) if total_f > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode frames from uploaded video file",
            )

        # Resize to standard 640x360 for calibration canvas
        frame_resized = cv2.resize(frame, (640, 360))
        _, encoded_img = cv2.imencode(".jpg", frame_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")
    finally:
        temp_path.unlink(missing_ok=True)


@router.post(
    "/upload",
    response_model=TaskResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload video and create bag counting task",
)
async def upload_video(
    file: UploadFile = File(...),
    line_start_x: int | None = Form(None),
    line_start_y: int | None = Form(None),
    line_end_x: int | None = Form(None),
    line_end_y: int | None = Form(None),
) -> dict[str, Any]:
    """Upload video file, validate format/integrity, and enqueue for processing."""
    settings = get_settings()
    db = get_db()
    queue = get_task_queue()

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must have a valid filename",
        )

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: {', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}",
        )

    task_id = str(uuid.uuid4())
    safe_filename = f"{task_id}_{Path(file.filename).name}"
    input_path = settings.UPLOADS_DIR / safe_filename
    output_path = settings.OUTPUTS_DIR / f"{task_id}_annotated.mp4"

    # Save uploaded file in chunks with size tracking
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_written = 0

    try:
        async with aiofiles.open(input_path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                total_written += len(chunk)
                if total_written > max_bytes:
                    input_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB",
                    )
                await out_file.write(chunk)
    except Exception as e:
        input_path.unlink(missing_ok=True)
        if isinstance(e, HTTPException):
            raise
        logger.error("Failed writing upload file: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded video file",
        ) from e

    # Validate video readability via OpenCV
    cap = cv2.VideoCapture(str(input_path))
    is_valid = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    cap.release()

    if not is_valid:
        input_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is corrupt or not a recognized video stream",
        )

    # Create task in SQLite database
    task = await db.create_task(
        task_id=task_id,
        filename=file.filename,
        input_path=str(input_path),
        output_path=str(output_path),
    )

    # Determine custom line coordinates if provided
    custom_line = None
    if (
        line_start_x is not None
        and line_start_y is not None
        and line_end_x is not None
        and line_end_y is not None
    ):
        custom_line = ((line_start_x, line_start_y), (line_end_x, line_end_y))

    # Dispatch to background inference queue
    queue.enqueue_task(
        task_id=task_id,
        input_path=input_path,
        output_path=output_path,
        line_coordinates=custom_line,
    )

    task["download_url"] = f"/api/tasks/{task_id}/download"
    return task


@router.get(
    "/{task_id}",
    response_model=TaskResponse,
    summary="Get task status and progress",
)
async def get_task_status(task_id: str) -> dict[str, Any]:
    """Retrieve full details, metrics, and progress for a task."""
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )
    task["download_url"] = f"/api/tasks/{task_id}/download"
    return task


@router.get(
    "",
    response_model=list[TaskListItem],
    summary="List recent video analysis tasks",
)
async def list_tasks(limit: int = 50) -> list[dict[str, Any]]:
    """List recent video analysis tasks."""
    db = get_db()
    return await db.list_tasks(limit=limit)


@router.get(
    "/{task_id}/download",
    summary="Download processed annotated video",
)
async def download_processed_video(task_id: str) -> FileResponse:
    """Download the final annotated MP4 video with detections and counter HUD."""
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    if task["status"] != TaskStatus.COMPLETED.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Task is in '{task['status']}' state. Video is only available once COMPLETED.",
        )

    output_path = Path(task["output_path"])
    if not output_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Annotated video file not found on disk",
        )

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=f"annotated_{task['filename']}",
    )
