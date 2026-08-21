"""Unit tests for Anomaly Detection strategies and Baseline Calibrator."""

import numpy as np

from src.cv.anomalies.base import AnomalyType
from src.cv.anomalies.baseline import AnomalyBaselineCalibrator
from src.cv.anomalies.jam import ConveyorJamAnomalyDetector
from src.cv.anomalies.overlap import BagOverlapAnomalyDetector
from src.cv.anomalies.reverse import ReverseMotionAnomalyDetector
from src.cv.base import Track


def test_jam_anomaly_detector() -> None:
    """Test conveyor jam detector flags stationary bag after threshold duration."""
    detector = ConveyorJamAnomalyDetector(
        jam_duration_sec=1.0, speed_threshold_px_per_sec=2.0, fps=10.0
    )

    # Stationary track with 0 velocity
    track = Track(
        track_id=42,
        x1=200.0,
        y1=200.0,
        x2=300.0,
        y2=300.0,
        confidence=0.9,
        age=10,
        history=[(250.0, 250.0)] * 15,
    )

    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # Feed 10 frames (1.0 second)
    events = []
    for f in range(11):
        evs = detector.check(
            frame_idx=f,
            timestamp=f * 0.1,
            detections=[],
            tracks=[track],
            frame=dummy_frame,
        )
        events.extend(evs)

    assert len(events) >= 1
    assert events[0]["type"] == AnomalyType.CONVEYOR_JAM


def test_overlap_anomaly_detector() -> None:
    """Test bag overlap detector flags abnormally large bounding box relative to calibrated baseline."""
    calibrator = AnomalyBaselineCalibrator(warmup_count=1)
    calibrator.median_area = 10000.0  # Normal single bag area
    calibrator._is_calibrated = True

    detector = BagOverlapAnomalyDetector(calibrator=calibrator, area_ratio_threshold=1.8)

    # Overlapping double bag with area 25,000 (2.5x of baseline)
    track = Track(
        track_id=7,
        x1=100.0,
        y1=100.0,
        x2=350.0,  # w = 250
        y2=200.0,  # h = 100 -> area = 25,000
        confidence=0.95,
        age=6,
    )

    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    events = detector.check(
        frame_idx=10,
        timestamp=0.4,
        detections=[],
        tracks=[track],
        frame=dummy_frame,
    )

    assert len(events) == 1
    assert events[0]["type"] == AnomalyType.BAG_OVERLAP
    assert events[0]["metrics"]["ratio"] >= 1.8


def test_reverse_motion_anomaly_detector() -> None:
    """Test reverse motion detector flags objects moving opposite to conveyor flow."""
    # Conveyor flows dx < 0, dy > 0 (expected_dx=-1, expected_dy=1)
    detector = ReverseMotionAnomalyDetector(
        expected_dx=-1.0, expected_dy=1.0, angle_threshold_deg=120.0
    )

    # Track moving backwards: dx = +50, dy = -50
    track = Track(
        track_id=12,
        x1=300.0,
        y1=100.0,
        x2=400.0,
        y2=200.0,
        confidence=0.9,
        age=10,
        history=[(200.0, 200.0), (250.0, 150.0), (350.0, 100.0)],
    )

    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    events = detector.check(
        frame_idx=10,
        timestamp=0.4,
        detections=[],
        tracks=[track],
        frame=dummy_frame,
    )

    assert len(events) == 1
    assert events[0]["type"] == AnomalyType.REVERSE_MOTION
