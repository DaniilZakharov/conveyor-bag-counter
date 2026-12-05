"""End-to-end integration and background worker processing tests."""

import tempfile
from pathlib import Path

from config.settings import Settings
from src.cv.pipeline import VideoPipeline


def test_end_to_end_synthetic_video_pipeline(synthetic_video_path: Path) -> None:
    """E2E Integration Test: Runs full CV pipeline on a synthetic conveyor video and verifies output artifacts."""
    output_dir = tempfile.mkdtemp()
    output_video = Path(output_dir) / "test_out_annotated.mp4"

    pipeline = VideoPipeline(settings=Settings(DETECTOR_BACKEND="heuristic"))
    result = pipeline.process_video(
        input_path=synthetic_video_path,
        output_path=output_video,
    )

    # 1. Output file must exist and be non-empty
    assert output_video.exists()
    assert output_video.stat().st_size > 0

    # 2. Total frames must match synthetic input (75 frames = 3 sec at 25 fps)
    assert result["total_frames"] == 75

    # 3. Bag count must detect the passing bag across the line
    assert result["total_bag_count"] >= 1

    # 4. Processing metrics must be populated
    assert result["average_fps"] > 0
    assert "anomalies" in result
    assert "crossing_events" in result

    # Cleanup
    if output_video.exists():
        output_video.unlink(missing_ok=True)


def test_benchmark_does_not_fabricate_onnx_metrics(tmp_path: Path) -> None:
    """When ONNX model is missing, run_benchmark reports available=False instead of fake speedup."""
    from src.cv.export_onnx import run_benchmark

    res = run_benchmark(
        iterations=2, warmup_iterations=1, onnx_model_path=tmp_path / "missing.onnx"
    )
    assert res["onnxruntime"]["available"] is False
    assert res["speedup_factor"] == "N/A"
    if not res["pytorch"]["available"]:
        assert res["pytorch"]["fps"] == 0.0


async def test_db_complete_task_and_analytics_bugfixes(tmp_path: Path, monkeypatch: object) -> None:
    """Verify duration_sec persistence, current_frame update, and abnormal_size -> bag_defect."""
    import pytest

    from src.api.routers import analytics as analytics_router
    from src.core.database import DatabaseManager
    from src.cv.anomalies.base import AnomalySeverity, AnomalyType

    mp = monkeypatch  # type: ignore[assignment]
    assert isinstance(mp, pytest.MonkeyPatch)
    db = DatabaseManager(db_path=tmp_path / "test.db")
    await db.init_db()
    await db.create_task("t1", "v.mp4", str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4"))
    await db.insert_anomalies(
        "t1",
        [
            {
                "type": AnomalyType.ABNORMAL_SIZE,
                "severity": AnomalySeverity.INFO,
                "timestamp_sec": 1.2,
                "frame_idx": 36,
                "description": "torn bag",
            }
        ],
    )
    await db.complete_task(
        task_id="t1",
        bag_count=3,
        anomalies_count=1,
        total_frames=90,
        average_fps=45.0,
        duration_sec=3.0,
    )

    task = await db.get_task("t1")
    assert task is not None
    assert task["current_frame"] == 90
    assert task["duration_sec"] == 3.0

    mp.setattr(analytics_router, "get_db", lambda: db)
    mp.setattr(analytics_router, "_AL_DIR", tmp_path / "al")
    mp.setattr(analytics_router, "_AL_TASKS_FILE", tmp_path / "al" / "tasks.json")

    summary = await analytics_router.get_task_analytics("t1")
    assert summary["duration_sec"] == 3.0  # uses real video duration, not 90 / 25.0 = 3.6

    fb = await analytics_router.submit_active_learning_feedback("t1", 0)
    assert fb["anomaly_type"] == "abnormal_size"
    queue = await analytics_router.get_active_learning_queue()
    assert queue["tasks"][0]["data"]["suggested_label"] == "bag_defect"


async def test_watchdog_recovers_processing_and_queued_tasks(tmp_path: Path) -> None:
    """Startup watchdog marks orphaned PROCESSING and QUEUED tasks as FAILED."""
    from src.core.database import DatabaseManager
    from src.core.watchdog import run_startup_watchdog

    db_path = tmp_path / "watchdog.db"
    db = DatabaseManager(db_path=db_path)
    await db.init_db()
    await db.create_task("queued-1", "a.mp4", "in.mp4", "out.mp4")
    await db.create_task("proc-1", "b.mp4", "in.mp4", "out.mp4")
    await db.update_task_progress("proc-1", 10, 100, 20.0, 2, 0)
    await db.create_task("done-1", "c.mp4", "in.mp4", "out.mp4")
    await db.complete_task("done-1", 5, 0, 100, 25.0)

    recovered = await run_startup_watchdog(db_path=db_path)
    assert recovered == 2

    q_task = await db.get_task("queued-1")
    p_task = await db.get_task("proc-1")
    d_task = await db.get_task("done-1")
    assert q_task is not None and q_task["status"] == "FAILED"
    assert p_task is not None and p_task["status"] == "FAILED"
    assert d_task is not None and d_task["status"] == "COMPLETED"


def test_emit_progress_accumulates_anomalies_and_restarts_dead_worker() -> None:
    """Progress payloads carry cumulative anomaly counts and enqueue_task revives dead workers."""
    import queue

    from src.core.task_queue import TaskQueueManager, _emit_progress

    q: queue.Queue[dict[str, object]] = queue.Queue()
    counter = [0]
    _emit_progress(q, "t1", counter, 5, 100, 20.0, 1, [{"type": "jam"}, {"type": "overlap"}])
    _emit_progress(q, "t1", counter, 10, 100, 21.0, 2, [])
    _emit_progress(q, "t1", counter, 15, 100, 22.0, 3, [{"type": "reverse"}])

    m1, m2, m3 = q.get(), q.get(), q.get()
    assert m1["total_anomalies_count"] == 2
    assert m2["total_anomalies_count"] == 2
    assert m3["total_anomalies_count"] == 3

    mgr = TaskQueueManager()
    started = [0]

    class _DeadProc:
        pid = 99999
        exitcode = 137

        @staticmethod
        def is_alive() -> bool:
            return False

    mgr.worker_process = _DeadProc()  # type: ignore[assignment]
    mgr.start = lambda: started.__setitem__(0, started[0] + 1)  # type: ignore[method-assign]
    mgr.enqueue_task("t1", "in.mp4", "out.mp4")
    assert started[0] == 1


def test_ffmpeg_encoder_handles_odd_dimensions_and_reports_errors(tmp_path: Path) -> None:
    """FFmpeg encoder scales odd frame sizes for yuv420p and raises on non-zero exit."""
    import shutil
    import subprocess
    import sys

    import numpy as np
    import pytest

    from src.cv.encoder import FFmpegVideoEncoder

    if shutil.which("ffmpeg"):
        odd_out = tmp_path / "odd.mp4"
        frame = np.zeros((121, 161, 3), dtype=np.uint8)
        with FFmpegVideoEncoder(odd_out, width=161, height=121, fps=10.0) as enc:
            for _ in range(5):
                enc.write_frame(frame)
        assert odd_out.exists() and odd_out.stat().st_size > 0

    # Simulate a failing FFmpeg subprocess exit code
    enc = FFmpegVideoEncoder.__new__(FFmpegVideoEncoder)
    enc.opencv_writer = None
    enc._stderr_file = None
    enc.process = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(1)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with pytest.raises(RuntimeError, match="FFmpeg encoding failed"):
        enc.close()


async def test_ws_manager_handles_concurrent_disconnect_and_prunes_empty() -> None:
    """WebSocket broadcast iterates a snapshot and prunes empty task connection sets."""
    from src.api.ws_manager import WebSocketConnectionManager

    mgr = WebSocketConnectionManager()

    class _FakeWS:
        def __init__(self, fail: bool = False, mutate: bool = False) -> None:
            self.fail = fail
            self.mutate = mutate
            self.messages: list[str] = []

        async def accept(self) -> None:
            pass

        async def send_text(self, text: str) -> None:
            if self.mutate:
                mgr.disconnect(self, task_id="t1")  # type: ignore[arg-type]
            if self.fail:
                raise RuntimeError("broken pipe")
            self.messages.append(text)

    ws1 = _FakeWS(mutate=True)
    ws2 = _FakeWS(fail=True)
    await mgr.connect(ws1, task_id="t1")  # type: ignore[arg-type]
    await mgr.connect(ws2, task_id="t1")  # type: ignore[arg-type]

    # Must not raise RuntimeError: Set changed size during iteration, and must prune key "t1"
    await mgr.broadcast_task_update("t1", {"event": "progress", "bag_count": 1})
    assert "t1" not in mgr.active_connections


def test_pipeline_detector_threshold_and_crossing_filenames(tmp_path: Path) -> None:
    """Pipeline exposes low-conf detections to ByteTrack and writes matching crossing filenames."""
    from src.cv.pipeline import crossing_image_name

    settings = Settings(DETECTOR_BACKEND="heuristic", OUTPUTS_DIR=tmp_path)
    pipeline = VideoPipeline(settings=settings)
    assert pipeline.detector.confidence_threshold <= settings.TRACK_LOW_THRESH  # type: ignore[attr-defined]

    # Two crossings at timestamp 1.349s -> round(1.349, 2)=1.35 -> both writer and reader agree
    name1 = crossing_image_name(1, 10, 34, round(1.349, 2))
    name2 = crossing_image_name(2, 11, 34, round(1.349, 2))
    assert name1 != name2
    assert "t001.4s" in name1 and "t001.4s" in name2
