"""FastAPI router for task analytics, crossing keyframes, CSV/JSON exports, and Active Learning."""

import csv
import io
import json
import logging
import zipfile
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Response, status
from fastapi.responses import FileResponse, JSONResponse

from config.settings import get_settings
from src.api.schemas.anomaly import AnomalyAnalyticsSummary
from src.core.database import get_db
from src.cv.anomalies.base import AnomalyType
from src.cv.pipeline import crossing_image_name

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tasks", tags=["Analytics & Active Learning"])


def _get_crossings_root() -> Path:
    return get_settings().OUTPUTS_DIR / "crossings"


def _safe_subpath(base_dir: Path, *parts: str) -> Path:
    """Resolve child path inside base_dir, rejecting path traversal and separators."""
    for part in parts:
        if not part or "/" in part or "\\" in part or part in (".", "..") or "\x00" in part:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid path identifier",
            )
    base_resolved = base_dir.resolve()
    target = (base_resolved.joinpath(*parts)).resolve()
    if not target.is_relative_to(base_resolved):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid path identifier",
        )
    return target


_AL_DIR = Path("data/active_learning")
_AL_TASKS_FILE = _AL_DIR / "label_studio_tasks.json"
_TRUCK_CSV_FIELDS = (
    "truck_id",
    "start_time_sec",
    "end_time_sec",
    "duration_sec",
    "loaded_bags_count",
    "stranded_on_belt_count",
    "net_loaded",
)


async def _get_task_or_404(task_id: str) -> dict[str, Any]:
    task = await get_db().get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Task '{task_id}' not found"
        )
    return task


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning("Error reading %s: %s", path.name, e)
        return []


def _parse_truck_batches(task: dict[str, Any]) -> list[dict[str, Any]]:
    raw = task.get("truck_batches_json")
    return json.loads(raw) if raw else []


def _csv_response(headers: Sequence[str], rows: Iterable[Sequence[Any]], filename: str) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.get(
    "/{task_id}/crossings", summary="Get all bag crossing keyframe events for visual debugging"
)
async def get_task_crossings(task_id: str) -> list[dict[str, Any]]:
    """Retrieve list of all bag crossing events with keyframe URLs and timestamps."""
    crossings_dir = _safe_subpath(_get_crossings_root(), task_id)
    crossings_json = _safe_subpath(get_settings().OUTPUTS_DIR, f"{task_id}_crossings.json")
    events = _read_json_list(crossings_json)
    if crossings_dir.exists():
        for ev in events:
            img_name = ev.get("image_name") or crossing_image_name(
                ev["total_count"], ev["track_id"], ev["frame_idx"], ev["timestamp_sec"]
            )
            ev["image_name"] = img_name
            ev["image_url"] = f"/api/tasks/{task_id}/crossings/{img_name}"
    return events


@router.get(
    "/{task_id}/crossings/{image_name}", summary="Download single bag crossing keyframe image"
)
async def get_crossing_image(task_id: str, image_name: str) -> FileResponse:
    """Serve crossing keyframe JPEG image."""
    img_path = _safe_subpath(_get_crossings_root(), task_id, image_name)
    if not img_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Crossing image '{image_name}' not found"
        )
    return FileResponse(path=img_path, media_type="image/jpeg", filename=img_path.name)


@router.get(
    "/{task_id}/export/crossings.zip",
    summary="Download ZIP archive of all bag crossing keyframes",
)
async def export_crossings_zip(task_id: str) -> Response:
    """Bundle all crossing keyframes and debug metadata into a downloadable ZIP archive."""
    crossings_dir = _safe_subpath(_get_crossings_root(), task_id)
    images = sorted(crossings_dir.glob("*.jpg")) if crossings_dir.exists() else []
    if not images:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No crossing keyframes available for this task",
        )
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for img_path in images:
            zf.write(img_path, arcname=f"keyframes/{img_path.name}")
        crossings_json = _safe_subpath(get_settings().OUTPUTS_DIR, f"{task_id}_crossings.json")
        if crossings_json.exists():
            zf.write(crossings_json, arcname="crossings_metadata.json")
    return Response(
        content=zip_buf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=task_{task_id[:8]}_crossing_keyframes.zip"
        },
    )


@router.get(
    "/{task_id}/analytics",
    response_model=AnomalyAnalyticsSummary,
    summary="Get aggregated task analytics and anomaly log",
)
async def get_task_analytics(task_id: str) -> dict[str, Any]:
    """Retrieve full anomaly breakdown, type distribution, summary metrics, and truck sessions."""
    task = await _get_task_or_404(task_id)
    anomalies = await get_db().get_anomalies_for_task(task_id)
    duration = task.get("duration_sec") or (task.get("total_frames", 0) / 25.0)
    return {
        "task_id": task_id,
        "total_bags_counted": task.get("bag_count", 0),
        "total_anomalies": len(anomalies),
        "anomalies_by_type": dict(Counter(a["type"] for a in anomalies)),
        "anomalies_by_severity": dict(Counter(a["severity"] for a in anomalies)),
        "average_fps": task.get("fps", 0.0),
        "total_frames": task.get("total_frames", 0),
        "duration_sec": round(float(duration), 2),
        "truck_batches": _parse_truck_batches(task),
        "anomalies": anomalies,
    }


@router.get("/{task_id}/trucks", summary="Get vehicle/batch loading session breakdown")
async def get_task_truck_batches(task_id: str) -> JSONResponse:
    """Retrieve list of truck loading sessions, loaded bags, and undelivered belt bags."""
    task = await _get_task_or_404(task_id)
    truck_batches = _parse_truck_batches(task)
    return JSONResponse(
        content={
            "task_id": task_id,
            "total_trucks": len(truck_batches),
            "total_loaded_bags": task.get("bag_count", 0),
            "truck_batches": truck_batches,
        }
    )


@router.get("/{task_id}/export/trucks.csv", summary="Export truck loading breakdown as CSV")
async def export_trucks_csv(task_id: str) -> Response:
    """Export truck loading batch report as downloadable CSV file."""
    truck_batches = _parse_truck_batches(await _get_task_or_404(task_id))
    rows = ([b.get(f) for f in _TRUCK_CSV_FIELDS] for b in truck_batches)
    return _csv_response(_TRUCK_CSV_FIELDS, rows, f"trucks_{task_id}.csv")


@router.get("/{task_id}/export/csv", summary="Export anomaly event log as CSV")
async def export_anomalies_csv(task_id: str) -> Response:
    """Export task anomaly events as a downloadable CSV file."""
    await _get_task_or_404(task_id)
    anomalies = await get_db().get_anomalies_for_task(task_id)
    headers = (
        "task_id",
        "type",
        "severity",
        "timestamp_sec",
        "frame_idx",
        "track_id",
        "description",
        "created_at",
    )
    rows = (
        [
            task_id,
            a["type"],
            a["severity"],
            a["timestamp_sec"],
            a["frame_idx"],
            a.get("track_id", ""),
            a["description"],
            a.get("created_at", ""),
        ]
        for a in anomalies
    )
    return _csv_response(headers, rows, f"anomalies_{task_id}.csv")


@router.get("/{task_id}/export/json", summary="Export full task analytical report as JSON")
async def export_analytics_json(task_id: str) -> JSONResponse:
    """Export full task metrics, crossings, and anomalies as JSON."""
    return JSONResponse(
        content=await get_task_analytics(task_id),
        headers={"Content-Disposition": f"attachment; filename=report_{task_id}.json"},
    )


@router.post(
    "/{task_id}/anomalies/{anomaly_index}/feedback",
    summary="Send anomaly frame to Active Learning / Label Studio annotation queue",
)
async def submit_active_learning_feedback(task_id: str, anomaly_index: int) -> dict[str, Any]:
    """Extract keyframe of anomaly and queue sample for dataset enrichment and model fine-tuning."""
    task = await _get_task_or_404(task_id)
    anomalies = await get_db().get_anomalies_for_task(task_id)
    if not (0 <= anomaly_index < len(anomalies)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Anomaly with index {anomaly_index} not found for task '{task_id}'",
        )

    anomaly = anomalies[anomaly_index]
    frame_idx = anomaly.get("frame_idx", 0)
    timestamp_sec = anomaly.get("timestamp_sec", 0.0)
    anomaly_type = str(anomaly["type"]).lower()

    img_dir = _AL_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_filename = f"{task_id[:8]}_f{frame_idx}_{anomaly_type}.jpg"
    img_path = img_dir / img_filename

    input_path = Path(task["input_path"])
    if input_path.exists():
        cap = cv2.VideoCapture(str(input_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            cv2.imwrite(str(img_path), frame)

    is_defect = anomaly_type == AnomalyType.ABNORMAL_SIZE.value
    ls_task = {
        "id": f"{task_id[:8]}_{anomaly_index}",
        "data": {
            "image": f"/data/active_learning/images/{img_filename}",
            "task_id": task_id,
            "frame_idx": frame_idx,
            "timestamp_sec": timestamp_sec,
            "suggested_label": "bag_defect" if is_defect else "bag",
            "anomaly_type": anomaly_type,
            "severity": anomaly["severity"],
            "description": anomaly["description"],
        },
        "annotations": [],
        "predictions": [
            {
                "model_version": "rtmdet-tiny-v1",
                "result": [
                    {
                        "from_name": "label",
                        "to_name": "image",
                        "type": "rectanglelabels",
                        "value": {
                            "rectanglelabels": [anomaly_type],
                            "x": 25.0,
                            "y": 25.0,
                            "width": 50.0,
                            "height": 50.0,
                        },
                    }
                ],
            }
        ],
    }

    existing_tasks = _read_json_list(_AL_TASKS_FILE)
    if ls_task["id"] not in {t.get("id") for t in existing_tasks}:
        existing_tasks.append(ls_task)
        _AL_TASKS_FILE.write_text(json.dumps(existing_tasks, indent=2), encoding="utf-8")

    logger.info(
        "Active learning sample saved: %s (Total in queue: %d)", img_filename, len(existing_tasks)
    )
    return {
        "status": "queued_for_label_studio",
        "sample_id": ls_task["id"],
        "image_path": str(img_path),
        "frame_idx": frame_idx,
        "timestamp_sec": timestamp_sec,
        "anomaly_type": anomaly_type,
        "total_queued": len(existing_tasks),
        "label_studio_export": str(_AL_TASKS_FILE),
    }


@router.get(
    "/active-learning/queue",
    summary="Get total count and items in Active Learning annotation queue",
)
async def get_active_learning_queue() -> dict[str, Any]:
    """Retrieve summary of all flagged anomaly frames waiting in Label Studio dataset."""
    tasks = _read_json_list(_AL_TASKS_FILE)
    return {
        "total_queued": len(tasks),
        "tasks": tasks,
        "export_url": "/api/tasks/active-learning/export.json",
    }


@router.get(
    "/active-learning/export.json",
    summary="Download full Label Studio dataset export JSON",
)
async def export_label_studio_json() -> Response:
    """Download ready-to-import Label Studio dataset."""
    if not _AL_TASKS_FILE.exists():
        return JSONResponse(content=[])
    return FileResponse(
        path=_AL_TASKS_FILE,
        media_type="application/json",
        filename="label_studio_conveyor_bags.json",
    )
