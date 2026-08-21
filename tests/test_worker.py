"""End-to-end integration and background worker processing tests."""

import tempfile
from pathlib import Path

from src.cv.pipeline import VideoPipeline


def test_end_to_end_synthetic_video_pipeline(synthetic_video_path: Path) -> None:
    """E2E Integration Test: Runs full CV pipeline on a synthetic conveyor video and verifies output artifacts."""
    output_dir = tempfile.mkdtemp()
    output_video = Path(output_dir) / "test_out_annotated.mp4"

    pipeline = VideoPipeline()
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
