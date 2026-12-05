"""Integration tests for FastAPI endpoints, database, and validation rules."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_healthcheck(client: TestClient) -> None:
    """Test /health endpoint returns healthy status and device info."""
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "device" in data


def test_system_info(client: TestClient) -> None:
    """Test /api/system/info returns hardware and detector backend specifications."""
    res = client.get("/api/system/info")
    assert res.status_code == 200
    data = res.json()
    assert "device" in data
    assert "detector_backend" in data
    assert "onnx_model_ready" in data
    assert "cuda_available" in data
    assert "default_line" in data


def test_system_benchmark(client: TestClient) -> None:
    """Test /api/system/benchmark executes real ONNX Runtime inference benchmark."""
    res = client.get("/api/system/benchmark?iterations=5")
    assert res.status_code == 200
    data = res.json()
    assert "pytorch" in data
    assert "onnxruntime" in data
    assert "speedup_factor" in data
    if data["onnxruntime"]["available"]:
        assert data["onnxruntime"]["fps"] > 0


def test_active_learning_queue(client: TestClient) -> None:
    """Test /api/tasks/active-learning/queue returns list and count."""
    res = client.get("/api/tasks/active-learning/queue")
    assert res.status_code == 200
    data = res.json()
    assert "total_queued" in data
    assert isinstance(data["tasks"], list)


def test_upload_invalid_file_extension(client: TestClient) -> None:
    """Test upload fails with 400 for unsupported file types (e.g. .txt)."""
    files = {"file": ("malicious.txt", b"not a video file", "text/plain")}
    res = client.post("/api/tasks/upload", files=files)
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_get_task_crossings(client: TestClient) -> None:
    """Test retrieving crossings list for a task ID."""
    res = client.get("/api/tasks/some-task-uuid/crossings")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_get_nonexistent_task(client: TestClient) -> None:
    """Test retrieving non-existent task ID returns 404."""
    res = client.get("/api/tasks/non-existent-uuid-12345")
    assert res.status_code == 404


def test_preview_frame_validates_extension_and_size(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preview frame endpoint rejects invalid extensions and oversized payloads."""
    from config.settings import get_settings

    bad_ext = client.post(
        "/api/tasks/preview-frame",
        files={"file": ("not_video.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    settings = get_settings()
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
    oversized = client.post(
        "/api/tasks/preview-frame",
        files={"file": ("big.mp4", b"0" * (1024 * 1024 + 64), "video/mp4")},
    )
    assert oversized.status_code == 413


def test_safe_subpath_blocks_path_traversal(tmp_path: object) -> None:
    """Path traversal attempts in crossing endpoints raise HTTP 400."""
    from pathlib import Path

    from fastapi import HTTPException

    from src.api.routers.analytics import _safe_subpath

    base = Path(str(tmp_path)) / "crossings"
    base.mkdir(parents=True, exist_ok=True)

    for bad in ("..", "../secret.jpg", "..\\secret.jpg", "a/b.jpg", "a\\b.jpg", ""):
        with pytest.raises(HTTPException) as exc_info:
            _safe_subpath(base, "task-1", bad)
        assert exc_info.value.status_code == 400

    valid = _safe_subpath(base, "task-1", "crossing_001.jpg")
    assert valid == (base / "task-1" / "crossing_001.jpg").resolve()


def test_resolve_custom_line_scales_canvas_and_normalized_coords() -> None:
    """Line coordinates scale from canvas ref size or [0..1] normalized space to video resolution."""
    from src.api.routers.tasks import _resolve_custom_line

    # Canvas 640x360 -> 1920x1080 (3x)
    scaled = _resolve_custom_line(
        line_start_x=100,
        line_start_y=300,
        line_end_x=500,
        line_end_y=300,
        line_ref_width=640,
        line_ref_height=360,
        video_width=1920,
        video_height=1080,
    )
    assert scaled == ((300, 900), (1500, 900))

    # Normalized [0..1] -> 1280x720
    norm = _resolve_custom_line(
        line_start_x=0.1,
        line_start_y=0.5,
        line_end_x=0.9,
        line_end_y=0.5,
        line_ref_width=None,
        line_ref_height=None,
        video_width=1280,
        video_height=720,
    )
    assert norm == ((128, 360), (1152, 360))

    # Direct pixel coords without ref dimensions stay in target video space
    direct = _resolve_custom_line(
        line_start_x=200,
        line_start_y=500,
        line_end_x=800,
        line_end_y=500,
        line_ref_width=None,
        line_ref_height=None,
        video_width=1280,
        video_height=720,
    )
    assert direct == ((200, 500), (800, 500))
