"""FastAPI router for task submission, status polling, and video download."""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any

import aiofiles
import cv2
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse

from config.settings import get_settings
from src.api.schemas.tasks import TaskListItem, TaskResponse, TaskStatus
from src.core.database import get_db
from src.core.task_queue import get_task_queue
from src.cv.pipeline import scale_line_coordinates

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tasks", tags=["Tasks"])


async def _get_task_or_404(task_id: str) -> dict[str, Any]:
    task = await get_db().get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Task '{task_id}' not found"
        )
    return task


def _validate_upload_extension(filename: str | None) -> str:
    settings = get_settings()
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="File must have a valid filename"
        )
    file_ext = Path(filename).suffix.lower()
    if file_ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(settings.ALLOWED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: {allowed}",
        )
    return file_ext


async def _save_upload_with_limit(file: UploadFile, target_path: Path, max_size_mb: int) -> None:
    max_bytes = max_size_mb * 1024 * 1024
    total_written = 0
    try:
        async with aiofiles.open(target_path, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {max_size_mb}MB",
                    )
                await out.write(chunk)
    except HTTPException:
        target_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        target_path.unlink(missing_ok=True)
        logger.error("Failed writing upload file: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded video file",
        ) from e


def _decode_preview_jpeg(video_path: Path) -> tuple[bytes, int, int] | None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(25, max(0, total_f // 4)) if total_f > 0 else 0)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret or frame is None:
            return None
        ok, encoded = cv2.imencode(
            ".jpg", cv2.resize(frame, (640, 360)), [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )
        if not ok:
            return None
        return encoded.tobytes(), width, height
    finally:
        cap.release()


def _probe_video_stream(video_path: Path) -> tuple[bool, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        is_valid = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return is_valid, width, height
    finally:
        cap.release()


def _resolve_custom_line(
    line_start_x: float | None,
    line_start_y: float | None,
    line_end_x: float | None,
    line_end_y: float | None,
    line_ref_width: int | None,
    line_ref_height: int | None,
    video_width: int,
    video_height: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if line_start_x is None or line_start_y is None or line_end_x is None or line_end_y is None:
        return None

    start = (line_start_x, line_start_y)
    end = (line_end_x, line_end_y)
    target = (video_width, video_height)

    if line_ref_width is not None and line_ref_height is not None:
        return scale_line_coordinates(start, end, (line_ref_width, line_ref_height), target)

    # Normalized [0..1] coordinates support when reference dimensions are omitted
    if all(0.0 <= v <= 1.0 for v in (*start, *end)):
        return scale_line_coordinates(start, end, (1.0, 1.0), target)

    return scale_line_coordinates(start, end, target, target)


@router.post(
    "/preview-frame", summary="Extract representative video keyframe for ROI line calibration"
)
async def extract_preview_frame(file: UploadFile = File(...)) -> Response:
    """Read a representative video keyframe via OpenCV and return a 640x360 JPEG."""
    settings = get_settings()
    file_ext = _validate_upload_extension(file.filename)
    temp_path = settings.UPLOADS_DIR / f"preview_temp_{uuid.uuid4().hex[:8]}{file_ext}"
    try:
        await _save_upload_with_limit(file, temp_path, settings.MAX_UPLOAD_SIZE_MB)
        decoded = await asyncio.to_thread(_decode_preview_jpeg, temp_path)
        if decoded is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode frames from uploaded video file",
            )
        jpeg_bytes, width, height = decoded
        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={"X-Video-Width": str(width), "X-Video-Height": str(height)},
        )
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
    line_start_x: float | None = Form(None),
    line_start_y: float | None = Form(None),
    line_end_x: float | None = Form(None),
    line_end_y: float | None = Form(None),
    line_ref_width: int | None = Form(None, gt=0),
    line_ref_height: int | None = Form(None, gt=0),
) -> dict[str, Any]:
    """Upload video file, validate format/integrity, and enqueue for processing."""
    settings = get_settings()
    _validate_upload_extension(file.filename)
    assert file.filename is not None

    task_id = str(uuid.uuid4())
    input_path = settings.UPLOADS_DIR / f"{task_id}_{Path(file.filename).name}"
    output_path = settings.OUTPUTS_DIR / f"{task_id}_annotated.mp4"

    await _save_upload_with_limit(file, input_path, settings.MAX_UPLOAD_SIZE_MB)

    is_valid, video_w, video_h = await asyncio.to_thread(_probe_video_stream, input_path)
    if not is_valid or video_w <= 0 or video_h <= 0:
        input_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is corrupt or not a recognized video stream",
        )

    task = await get_db().create_task(
        task_id=task_id,
        filename=file.filename,
        input_path=str(input_path),
        output_path=str(output_path),
    )
    custom_line = _resolve_custom_line(
        line_start_x=line_start_x,
        line_start_y=line_start_y,
        line_end_x=line_end_x,
        line_end_y=line_end_y,
        line_ref_width=line_ref_width,
        line_ref_height=line_ref_height,
        video_width=video_w,
        video_height=video_h,
    )
    get_task_queue().enqueue_task(task_id, input_path, output_path, line_coordinates=custom_line)
    task["download_url"] = f"/api/tasks/{task_id}/download"
    return task


@router.get("/{task_id}", response_model=TaskResponse, summary="Get task status and progress")
async def get_task_status(task_id: str) -> dict[str, Any]:
    """Retrieve full details, metrics, and progress for a task."""
    task = await _get_task_or_404(task_id)
    task["download_url"] = f"/api/tasks/{task_id}/download"
    return task


@router.get("", response_model=list[TaskListItem], summary="List recent video analysis tasks")
async def list_tasks(limit: int = 50) -> list[dict[str, Any]]:
    """List recent video analysis tasks."""
    return await get_db().list_tasks(limit=limit)


@router.get("/{task_id}/download", summary="Download processed annotated video")
async def download_processed_video(task_id: str) -> FileResponse:
    """Download the final annotated MP4 video with detections and counter HUD."""
    task = await _get_task_or_404(task_id)
    if task["status"] != TaskStatus.COMPLETED.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Task is in '{task['status']}' state. Video is only available once COMPLETED.",
        )
    output_path = Path(task["output_path"])
    if not output_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Annotated video file not found on disk"
        )
    return FileResponse(
        path=output_path, media_type="video/mp4", filename=f"annotated_{task['filename']}"
    )
