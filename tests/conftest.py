"""Pytest fixtures for CV and API tests."""

import tempfile
from collections.abc import AsyncGenerator, Generator
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.database import get_db
from src.cv.base import Detection


@pytest.fixture(autouse=True)
async def init_test_db() -> AsyncGenerator[None, None]:
    """Ensure SQLite test database tables exist before each test."""
    db = get_db()
    await db.init_db()
    yield


@pytest.fixture
def sample_detection() -> Detection:
    """Fixture providing a standard valid bag detection."""
    return Detection(
        x1=200.0,
        y1=150.0,
        x2=320.0,
        y2=250.0,
        confidence=0.85,
        class_id=0,
        class_name="bag",
    )


@pytest.fixture
def synthetic_video_path() -> Generator[Path, None, None]:
    """Generate a temporary 3-second synthetic video with a white bag traversing the conveyor line."""
    temp_dir = tempfile.mkdtemp()
    video_path = Path(temp_dir) / "synthetic_conveyor.mp4"

    fps = 25.0
    width = 640
    height = 360
    total_frames = 75  # 3 seconds

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    # Conveyor belt dark background
    # Bag moves diagonally from (420, 120) to (180, 320)
    for f in range(total_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)

        # Draw conveyor belt
        pts = np.array(
            [[260, 60], [380, 60], [290, 160], [250, 220], [175, 360], [30, 360]], np.int32
        )
        cv2.fillPoly(frame, [pts], (60, 60, 60))

        # Bag position interpolates across line from (100, 340) to (320, 80)
        alpha = f / float(total_frames)
        bx = int(100 * (1.0 - alpha) + 320 * alpha)
        by = int(340 * (1.0 - alpha) + 80 * alpha)

        # Draw white bag rectangle (area 70x45 = 3150 > minimum area threshold)
        cv2.rectangle(frame, (bx - 35, by - 22), (bx + 35, by + 22), (245, 245, 245), -1)

        writer.write(frame)

    writer.release()
    yield video_path

    # Cleanup
    if video_path.exists():
        video_path.unlink(missing_ok=True)
