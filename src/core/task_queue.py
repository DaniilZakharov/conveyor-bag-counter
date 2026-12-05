"""Dedicated background worker process and multiprocessing task queue (ADR-004)."""

import asyncio
import logging
import multiprocessing as mp
from functools import partial
from pathlib import Path
from typing import Any

from config.settings import get_settings
from src.core.database import get_db
from src.cv.pipeline import VideoPipeline

logger = logging.getLogger(__name__)


def _emit_progress(
    result_queue: Any,
    task_id: str,
    anomaly_counter: list[int],
    frame_idx: int,
    total_frames: int,
    fps: float,
    bag_count: int,
    anomalies: list[dict[str, Any]],
) -> None:
    anomaly_counter[0] += len(anomalies)
    result_queue.put(
        {
            "event": "progress",
            "task_id": task_id,
            "frame_idx": frame_idx,
            "total_frames": total_frames,
            "fps": round(fps, 1),
            "bag_count": bag_count,
            "anomalies": anomalies,
            "total_anomalies_count": anomaly_counter[0],
        }
    )


def _worker_process_entrypoint(task_queue: Any, result_queue: Any, stop_event: Any) -> None:
    """Background worker process executing the CV pipeline."""
    settings = get_settings()
    logger.info(
        "Worker process started (PID: %d). Initializing pipeline...", mp.current_process().pid
    )

    pipeline: VideoPipeline | None = None
    try:
        pipeline = VideoPipeline(settings=settings)
        pipeline.detector.load_model()
        logger.info("Worker pipeline warmed up and ready for tasks.")
    except Exception as e:
        logger.exception("Failed to initialize worker pipeline: %s", e)

    while not stop_event.is_set():
        task_id: str | None = None
        try:
            try:
                task_item = task_queue.get(timeout=1.0)
            except Exception:
                continue
            if task_item is None:
                break

            task_id, input_path, output_path, line_coords = task_item
            line_start, line_end = line_coords if line_coords else (None, None)
            logger.info(
                "Worker picked up Task %s (Input: %s, Line: %s)", task_id, input_path, line_coords
            )

            if pipeline is None:
                pipeline = VideoPipeline(settings=settings)
                pipeline.detector.load_model()

            anomaly_counter = [0]
            res = pipeline.process_video(
                input_path=input_path,
                output_path=output_path,
                progress_callback=partial(_emit_progress, result_queue, task_id, anomaly_counter),
                line_start=line_start,
                line_end=line_end,
            )
            result_queue.put({"event": "completed", "task_id": task_id, "result": res})
            logger.info("Worker successfully completed Task %s", task_id)
        except Exception as e:
            logger.exception("Error processing task in worker process: %s", e)
            if task_id is not None:
                result_queue.put({"event": "failed", "task_id": task_id, "error": str(e)})

    logger.info("Worker process terminating.")


class TaskQueueManager:
    """Manages worker process lifecycle and background task dispatching."""

    def __init__(self) -> None:
        self.task_queue: Any = mp.Queue()
        self.result_queue: Any = mp.Queue()
        self.stop_event: Any = mp.Event()
        self.worker_process: mp.Process | None = None
        self.db = get_db()
        self.ws_broadcast_callback: Any = None

    def start(self) -> None:
        """Start worker process if not already running."""
        if self.worker_process is None or not self.worker_process.is_alive():
            self.stop_event.clear()
            self.worker_process = mp.Process(
                target=_worker_process_entrypoint,
                args=(self.task_queue, self.result_queue, self.stop_event),
                daemon=True,
            )
            self.worker_process.start()
            logger.info("Inference worker process spawned with PID %s", self.worker_process.pid)

    def ensure_worker_alive(self) -> bool:
        """Restart the worker process if it is missing or exited unexpectedly.

        Returns True if a restart was triggered.
        """
        if self.stop_event.is_set():
            return False
        if self.worker_process is None or not self.worker_process.is_alive():
            if self.worker_process is not None:
                logger.warning(
                    "Inference worker (PID %s, exit=%s) died unexpectedly; restarting...",
                    self.worker_process.pid,
                    self.worker_process.exitcode,
                )
            self.start()
            return True
        return False

    async def start_result_listener(self) -> None:
        """Consume messages from result_queue, persist to SQLite, and broadcast over WebSocket."""
        logger.info("Starting async task result listener loop.")
        loop = asyncio.get_running_loop()
        active_task_id: str | None = None
        while True:
            try:
                try:
                    msg = await loop.run_in_executor(
                        None, lambda: self.result_queue.get(timeout=0.5)
                    )
                except Exception:
                    if (
                        not self.stop_event.is_set()
                        and self.worker_process is not None
                        and not self.worker_process.is_alive()
                    ):
                        exit_code = self.worker_process.exitcode
                        err_msg = f"Worker process crashed unexpectedly (exit code {exit_code})"
                        if active_task_id is not None:
                            await self.db.fail_task(active_task_id, err_msg)
                            if self.ws_broadcast_callback:
                                await self.ws_broadcast_callback(
                                    active_task_id,
                                    {
                                        "event": "failed",
                                        "task_id": active_task_id,
                                        "error": err_msg,
                                    },
                                )
                            active_task_id = None
                        self.ensure_worker_alive()
                    await asyncio.sleep(0.1)
                    continue

                event_type, task_id = msg.get("event"), msg.get("task_id")
                if event_type == "progress":
                    active_task_id = task_id
                    anomalies = msg.get("anomalies", [])
                    total_anomalies = int(msg.get("total_anomalies_count", len(anomalies)))
                    await self.db.update_task_progress(
                        task_id=task_id,
                        current_frame=msg["frame_idx"],
                        total_frames=msg["total_frames"],
                        fps=msg["fps"],
                        bag_count=msg["bag_count"],
                        anomalies_count=total_anomalies,
                    )
                    if anomalies:
                        await self.db.insert_anomalies(task_id, anomalies)
                elif event_type == "completed":
                    if active_task_id == task_id:
                        active_task_id = None
                    res = msg["result"]
                    await self.db.complete_task(
                        task_id=task_id,
                        bag_count=res["total_bag_count"],
                        anomalies_count=res["total_anomalies_count"],
                        total_frames=res["total_frames"],
                        average_fps=res["average_fps"],
                        truck_batches=res.get("truck_batches"),
                        duration_sec=res.get("duration_sec", 0.0),
                    )
                elif event_type == "failed":
                    if active_task_id == task_id:
                        active_task_id = None
                    await self.db.fail_task(task_id, msg.get("error", "Unknown error"))
                else:
                    continue

                if self.ws_broadcast_callback:
                    await self.ws_broadcast_callback(task_id, msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in result listener: %s", e)
                await asyncio.sleep(0.5)

    def enqueue_task(
        self,
        task_id: str,
        input_path: Path | str,
        output_path: Path | str,
        line_coordinates: tuple[tuple[int, int], tuple[int, int]] | None = None,
    ) -> None:
        """Enqueue task for worker processing, restarting the worker if it died."""
        self.ensure_worker_alive()
        self.task_queue.put((task_id, str(input_path), str(output_path), line_coordinates))
        logger.info("Enqueued task %s for processing (Line: %s)", task_id, line_coordinates)

    def stop(self) -> None:
        """Stop worker process cleanly."""
        self.stop_event.set()
        self.task_queue.put(None)
        if self.worker_process and self.worker_process.is_alive():
            self.worker_process.join(timeout=3.0)
            if self.worker_process.is_alive():
                self.worker_process.terminate()
        logger.info("Task queue manager stopped.")


_queue_manager_instance: TaskQueueManager | None = None


def get_task_queue() -> TaskQueueManager:
    """Singleton getter for TaskQueueManager."""
    global _queue_manager_instance
    if _queue_manager_instance is None:
        _queue_manager_instance = TaskQueueManager()
    return _queue_manager_instance
