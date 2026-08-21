"""Dedicated background worker process and multiprocessing task queue."""

import asyncio
import logging
import multiprocessing as mp
from collections.abc import Callable
from pathlib import Path
from typing import Any

from config.settings import get_settings
from src.core.database import get_db
from src.cv.pipeline import VideoPipeline

logger = logging.getLogger(__name__)


def _worker_process_entrypoint(
    task_queue: Any,
    result_queue: Any,
    stop_event: Any,
) -> None:
    """Dedicated background worker process executing inference pipeline."""
    settings = get_settings()
    logger.info(
        "Worker process started (PID: %d). Initializing pipeline...", mp.current_process().pid
    )

    pipeline: VideoPipeline | None = None
    try:
        pipeline = VideoPipeline(settings=settings)
        # Pre-warm model
        pipeline.detector.load_model()
        logger.info("Worker pipeline warmed up and ready for tasks.")
    except Exception as e:
        logger.exception("Failed to initialize worker pipeline: %s", e)

    while not stop_event.is_set():
        try:
            # Poll task queue with timeout
            try:
                task_item = task_queue.get(timeout=1.0)
            except Exception:
                continue

            if task_item is None:  # Sentinel to stop
                break

            if len(task_item) == 4:
                task_id, input_path, output_path, line_coords = task_item
            else:
                task_id, input_path, output_path = task_item
                line_coords = None

            line_start = line_coords[0] if line_coords else None
            line_end = line_coords[1] if line_coords else None

            logger.info(
                "Worker picked up Task %s (Input: %s, Line: %s)", task_id, input_path, line_coords
            )

            if pipeline is None:
                pipeline = VideoPipeline(settings=settings)
                pipeline.detector.load_model()

            def make_progress_bridge(
                curr_id: str,
            ) -> Callable[[int, int, float, int, list[dict[str, Any]]], None]:
                def progress_bridge(
                    frame_idx: int,
                    total_frames: int,
                    fps: float,
                    bag_count: int,
                    anomalies: list[dict[str, Any]],
                ) -> None:
                    result_queue.put(
                        {
                            "event": "progress",
                            "task_id": curr_id,
                            "frame_idx": frame_idx,
                            "total_frames": total_frames,
                            "fps": round(fps, 1),
                            "bag_count": bag_count,
                            "anomalies": anomalies,
                        }
                    )

                return progress_bridge

            res = pipeline.process_video(
                input_path=input_path,
                output_path=output_path,
                progress_callback=make_progress_bridge(task_id),
                line_start=line_start,
                line_end=line_end,
            )

            result_queue.put(
                {
                    "event": "completed",
                    "task_id": task_id,
                    "result": res,
                }
            )
            logger.info("Worker successfully completed Task %s", task_id)

        except Exception as e:
            logger.exception("Error processing task in worker process: %s", e)
            if "task_id" in locals():
                result_queue.put(
                    {
                        "event": "failed",
                        "task_id": task_id,
                        "error": str(e),
                    }
                )

    logger.info("Worker process terminating.")


class TaskQueueManager:
    """Manages worker process lifecycle and background task dispatching."""

    def __init__(self) -> None:
        self.task_queue: Any = mp.Queue()
        self.result_queue: Any = mp.Queue()
        self.stop_event: Any = mp.Event()
        self.worker_process: mp.Process | None = None
        self._listener_task: asyncio.Task[None] | None = None
        self.db = get_db()
        self.ws_broadcast_callback: Any = None

    def start(self) -> None:
        """Start worker process and async result consumer."""
        if self.worker_process is None or not self.worker_process.is_alive():
            self.stop_event.clear()
            self.worker_process = mp.Process(
                target=_worker_process_entrypoint,
                args=(self.task_queue, self.result_queue, self.stop_event),
                daemon=True,
            )
            self.worker_process.start()
            logger.info("Inference worker process spawned with PID %s", self.worker_process.pid)

    async def start_result_listener(self) -> None:
        """Background coroutine consuming messages from result_queue."""
        logger.info("Starting async task result listener loop.")
        while True:
            try:
                # Run blocking queue.get in executor
                loop = asyncio.get_running_loop()
                try:
                    msg = await loop.run_in_executor(
                        None, lambda: self.result_queue.get(timeout=0.5)
                    )
                except Exception:
                    await asyncio.sleep(0.1)
                    continue

                event_type = msg.get("event")
                task_id = msg.get("task_id")

                if event_type == "progress":
                    await self.db.update_task_progress(
                        task_id=task_id,
                        current_frame=msg["frame_idx"],
                        total_frames=msg["total_frames"],
                        fps=msg["fps"],
                        bag_count=msg["bag_count"],
                        anomalies_count=len(msg.get("anomalies", [])),
                    )
                    if msg.get("anomalies"):
                        await self.db.insert_anomalies(task_id, msg["anomalies"])

                    if self.ws_broadcast_callback:
                        await self.ws_broadcast_callback(task_id, msg)

                elif event_type == "completed":
                    res = msg["result"]
                    await self.db.complete_task(
                        task_id=task_id,
                        bag_count=res["total_bag_count"],
                        anomalies_count=res["total_anomalies_count"],
                        total_frames=res["total_frames"],
                        average_fps=res["average_fps"],
                        truck_batches=res.get("truck_batches"),
                    )
                    if self.ws_broadcast_callback:
                        await self.ws_broadcast_callback(task_id, msg)

                elif event_type == "failed":
                    await self.db.fail_task(task_id, msg.get("error", "Unknown error"))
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
        """Enqueue task for worker processing."""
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
