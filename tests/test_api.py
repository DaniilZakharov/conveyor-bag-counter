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
    """Test /api/system/info returns hardware specifications."""
    res = client.get("/api/system/info")
    assert res.status_code == 200
    data = res.json()
    assert "device" in data
    assert "cuda_available" in data
    assert "default_line" in data


def test_system_benchmark(client: TestClient) -> None:
    """Test /api/system/benchmark executes inference speed test."""
    res = client.get("/api/system/benchmark?iterations=20")
    assert res.status_code == 200
    data = res.json()
    assert "pytorch" in data
    assert "onnxruntime" in data
    assert "speedup_factor" in data
    assert data["pytorch"]["fps"] > 0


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
