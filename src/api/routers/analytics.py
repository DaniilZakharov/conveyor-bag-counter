import csv
import io
import json
import logging
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Response, status
from fastapi.responses import FileResponse, JSONResponse

from src.api.schemas.anomaly import AnomalyAnalyticsSummary
from src.core.database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tasks", tags=["Analytics & Active Learning"])


@router.get(
    "/{task_id}/crossings",
    summary="Get all bag crossing keyframe events for visual debugging",
)
async def get_task_crossings(task_id: str) -> list[dict[str, Any]]:
    """Retrieve list of all bag crossing events with keyframe URLs and timestamps."""
    crossings_dir = Path("data/outputs/crossings") / task_id
    crossings_json = Path("data/outputs") / f"{task_id}_crossings.json"

    events: list[dict[str, Any]] = []
    if crossings_json.exists():
        try:
            events = json.loads(crossings_json.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Error reading crossings.json: %s", e)

    if crossings_dir.exists():
        for ev in events:
            img_name = f"crossing_{ev['total_count']:03d}_track_{ev['track_id']}_frame_{ev['frame_idx']:05d}_t{ev['timestamp_sec']:05.1f}s.jpg"
            ev["image_name"] = img_name
            ev["image_url"] = f"/api/tasks/{task_id}/crossings/{img_name}"

    return events


@router.get(
    "/{task_id}/crossings/{image_name}",
    summary="Download single bag crossing keyframe image",
)
async def get_crossing_image(task_id: str, image_name: str) -> FileResponse:
    """Serve crossing keyframe JPEG image."""
    img_path = Path("data/outputs/crossings") / task_id / image_name
    if not img_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Crossing image '{image_name}' not found",
        )
    return FileResponse(path=img_path, media_type="image/jpeg", filename=image_name)


@router.get(
    "/{task_id}/export/crossings.zip",
    summary="Download ZIP archive of all bag crossing keyframes",
)
async def export_crossings_zip(task_id: str) -> Response:
    """Bundle all crossing keyframes and debug metadata into a downloadable ZIP archive."""
    crossings_dir = Path("data/outputs/crossings") / task_id
    if not crossings_dir.exists() or not list(crossings_dir.glob("*.jpg")):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No crossing keyframes available for this task",
        )

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for img_path in sorted(crossings_dir.glob("*.jpg")):
            zf.write(img_path, arcname=f"keyframes/{img_path.name}")

        crossings_json = Path("data/outputs") / f"{task_id}_crossings.json"
        if crossings_json.exists():
            zf.write(crossings_json, arcname="crossings_metadata.json")

    zip_buffer.seek(0)
    return Response(
        content=zip_buffer.getvalue(),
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
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    anomalies = await db.get_anomalies_for_task(task_id)

    # Compute type and severity distributions
    type_counts = Counter([a["type"] for a in anomalies])
    sev_counts = Counter([a["severity"] for a in anomalies])
    truck_batches = json.loads(task["truck_batches_json"]) if task.get("truck_batches_json") else []

    return {
        "task_id": task_id,
        "total_bags_counted": task.get("bag_count", 0),
        "total_anomalies": len(anomalies),
        "anomalies_by_type": dict(type_counts),
        "anomalies_by_severity": dict(sev_counts),
        "average_fps": task.get("fps", 0.0),
        "total_frames": task.get("total_frames", 0),
        "duration_sec": round(task.get("total_frames", 0) / 25.0, 2),
        "truck_batches": truck_batches,
        "anomalies": anomalies,
    }


@router.get(
    "/{task_id}/trucks",
    summary="Get vehicle/batch loading session breakdown",
)
async def get_task_truck_batches(task_id: str) -> JSONResponse:
    """Retrieve list of truck loading sessions, loaded bags, and undelivered belt bags."""
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    truck_batches = json.loads(task["truck_batches_json"]) if task.get("truck_batches_json") else []
    return JSONResponse(
        content={
            "task_id": task_id,
            "total_trucks": len(truck_batches),
            "total_loaded_bags": task.get("bag_count", 0),
            "truck_batches": truck_batches,
        }
    )


@router.get(
    "/{task_id}/export/trucks.csv",
    summary="Export truck loading breakdown as CSV",
)
async def export_trucks_csv(task_id: str) -> Response:
    """Export truck loading batch report as downloadable CSV file."""
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    truck_batches = json.loads(task["truck_batches_json"]) if task.get("truck_batches_json") else []

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "truck_id",
            "start_time_sec",
            "end_time_sec",
            "duration_sec",
            "loaded_bags_count",
            "stranded_on_belt_count",
            "net_loaded",
        ]
    )

    for b in truck_batches:
        writer.writerow(
            [
                b.get("truck_id"),
                b.get("start_time_sec"),
                b.get("end_time_sec"),
                b.get("duration_sec"),
                b.get("loaded_bags_count"),
                b.get("stranded_on_belt_count"),
                b.get("net_loaded"),
            ]
        )

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=trucks_{task_id}.csv"},
    )


@router.get(
    "/{task_id}/export/csv",
    summary="Export anomaly event log as CSV",
)
async def export_anomalies_csv(task_id: str) -> Response:
    """Export task anomaly events as a downloadable CSV file."""
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    anomalies = await db.get_anomalies_for_task(task_id)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "task_id",
            "type",
            "severity",
            "timestamp_sec",
            "frame_idx",
            "track_id",
            "description",
            "created_at",
        ]
    )

    for a in anomalies:
        writer.writerow(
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
        )

    csv_data = output.getvalue()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=anomalies_{task_id}.csv"},
    )


@router.get(
    "/{task_id}/export/json",
    summary="Export full task analytical report as JSON",
)
async def export_analytics_json(task_id: str) -> JSONResponse:
    """Export full task metrics, crossings, and anomalies as JSON."""
    analytics = await get_task_analytics(task_id)
    return JSONResponse(
        content=analytics,
        headers={"Content-Disposition": f"attachment; filename=report_{task_id}.json"},
    )


@router.post(
    "/{task_id}/anomalies/{anomaly_index}/feedback",
    summary="Send anomaly frame to Active Learning / Label Studio annotation queue",
)
async def submit_active_learning_feedback(task_id: str, anomaly_index: int) -> dict[str, Any]:
    """Extract keyframe of anomaly and queue sample for dataset enrichment and model fine-tuning."""
    db = get_db()
    task = await db.get_task(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    anomalies = await db.get_anomalies_for_task(task_id)
    if not anomalies or anomaly_index < 0 or anomaly_index >= len(anomalies):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Anomaly with index {anomaly_index} not found for task '{task_id}'",
        )

    anomaly = anomalies[anomaly_index]
    frame_idx = anomaly.get("frame_idx", 0)
    timestamp_sec = anomaly.get("timestamp_sec", 0.0)
    input_path = Path(task["input_path"])

    # Prepare active learning directory
    al_dir = Path("data/active_learning")
    img_dir = al_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    img_filename = f"{task_id[:8]}_f{frame_idx}_{anomaly['type'].lower()}.jpg"
    img_path = img_dir / img_filename

    # Extract exact video frame
    if input_path.exists():
        cap = cv2.VideoCapture(str(input_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            cv2.imwrite(str(img_path), frame)
        else:
            # Fallback dummy frame
            cv2.imwrite(str(img_path), 255 * (frame if frame is not None else 0))

    # Format Label Studio annotation task
    ls_task = {
        "id": f"{task_id[:8]}_{anomaly_index}",
        "data": {
            "image": f"/data/active_learning/images/{img_filename}",
            "task_id": task_id,
            "frame_idx": frame_idx,
            "timestamp_sec": timestamp_sec,
            "suggested_label": "bag_defect" if anomaly["type"] == "ABNORMAL_SIZE" else "bag",
            "anomaly_type": anomaly["type"],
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
                            "rectanglelabels": [anomaly["type"]],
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

    # Append to Label Studio dataset JSON
    tasks_file = al_dir / "label_studio_tasks.json"
    existing_tasks: list[dict[str, Any]] = []
    if tasks_file.exists():
        try:
            with open(tasks_file, encoding="utf-8") as f:
                existing_tasks = json.load(f)
        except Exception:
            existing_tasks = []

    # Update or append
    existing_ids = {t.get("id") for t in existing_tasks}
    if ls_task["id"] not in existing_ids:
        existing_tasks.append(ls_task)
        with open(tasks_file, "w", encoding="utf-8") as f:
            json.dump(existing_tasks, f, indent=2)

    logger.info(
        "Active learning sample saved: %s (Total in queue: %d)", img_filename, len(existing_tasks)
    )

    return {
        "status": "queued_for_label_studio",
        "sample_id": ls_task["id"],
        "image_path": str(img_path),
        "frame_idx": frame_idx,
        "timestamp_sec": timestamp_sec,
        "anomaly_type": anomaly["type"],
        "total_queued": len(existing_tasks),
        "label_studio_export": str(tasks_file),
    }


@router.get(
    "/active-learning/queue",
    summary="Get total count and items in Active Learning annotation queue",
)
async def get_active_learning_queue() -> dict[str, Any]:
    """Retrieve summary of all flagged anomaly frames waiting in Label Studio dataset."""
    tasks_file = Path("data/active_learning/label_studio_tasks.json")
    tasks: list[dict[str, Any]] = []
    if tasks_file.exists():
        try:
            with open(tasks_file, encoding="utf-8") as f:
                tasks = json.load(f)
        except Exception:
            tasks = []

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
    tasks_file = Path("data/active_learning/label_studio_tasks.json")
    if not tasks_file.exists():
        return JSONResponse(content=[])
    return FileResponse(
        path=tasks_file,
        media_type="application/json",
        filename="label_studio_conveyor_bags.json",
    )
