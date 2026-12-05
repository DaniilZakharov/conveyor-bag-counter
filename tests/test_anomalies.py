"""Unit tests for Anomaly Detection strategies and Baseline Calibrator."""

import numpy as np

from src.cv.anomalies.abnormal_size import AbnormalSizeAnomalyDetector
from src.cv.anomalies.base import AnomalyType
from src.cv.anomalies.baseline import AnomalyBaselineCalibrator
from src.cv.anomalies.jam import ConveyorJamAnomalyDetector
from src.cv.anomalies.overlap import BagOverlapAnomalyDetector
from src.cv.anomalies.reverse import ReverseMotionAnomalyDetector
from src.cv.base import Detection, Track
from src.cv.detector import MMDetectionDetector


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


def test_calibrator_requires_unique_mid_belt_tracks() -> None:
    """Repeated frames of one small top-edge glare track must never calibrate baseline."""
    calibrator = AnomalyBaselineCalibrator(warmup_count=3, min_observations=5)
    glare = Track(track_id=1, x1=263.0, y1=58.0, x2=298.0, y2=93.0, confidence=0.6, age=10)
    for _ in range(20):
        calibrator.update([glare])
    assert not calibrator.is_calibrated

    # Same valid track seen 10 times still counts as only 1 unique bag
    bag1 = Track(track_id=2, x1=150.0, y1=160.0, x2=250.0, y2=260.0, confidence=0.95, age=10)
    for _ in range(10):
        calibrator.update([bag1])
    assert not calibrator.is_calibrated

    bag2 = Track(track_id=3, x1=150.0, y1=160.0, x2=260.0, y2=260.0, confidence=0.95, age=10)
    bag3 = Track(track_id=4, x1=150.0, y1=160.0, x2=270.0, y2=260.0, confidence=0.95, age=10)
    calibrator.update([bag2, bag3])
    assert calibrator.is_calibrated
    assert 10000.0 <= calibrator.median_area <= 12000.0


def test_size_and_overlap_detectors_ignore_edge_clipped_and_uncalibrated() -> None:
    """Overlap and abnormal-size detectors stay silent before calibration and at tunnel edges."""
    calibrator = AnomalyBaselineCalibrator(warmup_count=5)
    overlap_det = BagOverlapAnomalyDetector(calibrator=calibrator, area_ratio_threshold=1.8)
    size_det = AbnormalSizeAnomalyDetector(calibrator=calibrator, min_size_ratio=0.35)
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)

    # Tiny bag clipped at top tunnel edge (cy=66)
    tunnel_bag = Track(track_id=9, x1=334.0, y1=60.0, x2=367.0, y2=72.0, confidence=0.8, age=10)
    assert size_det.check(10, 0.4, [], [tunnel_bag], dummy) == []
    assert overlap_det.check(10, 0.4, [], [tunnel_bag], dummy) == []

    calibrator.median_area = 11000.0
    calibrator._is_calibrated = True
    assert size_det.check(11, 0.44, [], [tunnel_bag], dummy) == []


def test_jam_detector_suppresses_jitter_spam() -> None:
    """A stationary bag that jitters by 2px must only emit one jam event, not spam."""
    detector = ConveyorJamAnomalyDetector(
        jam_duration_sec=1.0, speed_threshold_px_per_sec=2.0, fps=10.0, cooldown_sec=15.0
    )
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    events = []
    for f in range(35):
        # Tiny 2px jitter on frame 15 that briefly exceeds speed threshold
        jitter = 2.0 if f == 15 else 0.0
        history = [(250.0, 250.0)] * 10 + ([(252.0, 250.0)] if f == 15 else [])
        track = Track(
            track_id=42,
            x1=200.0 + jitter,
            y1=200.0,
            x2=300.0 + jitter,
            y2=300.0,
            confidence=0.9,
            age=10 + f,
            history=history,
        )
        events.extend(detector.check(f, f * 0.1, [], [track], dummy))
    assert len(events) == 1


def test_nested_duplicate_suppression() -> None:
    """Higher-confidence outer box suppresses nested duplicate while preserving adjacent bag."""
    outer = Detection(266.0, 90.0, 345.0, 137.0, 0.72, 0, "bag")
    nested = Detection(268.0, 105.0, 317.0, 136.0, 0.54, 0, "bag")
    adjacent = Detection(40.0, 270.0, 190.0, 355.0, 0.94, 0, "bag")

    filtered = MMDetectionDetector._suppress_nested_duplicates([outer, nested, adjacent])
    assert len(filtered) == 2
    assert nested not in filtered
    assert outer in filtered and adjacent in filtered


def test_calibrator_perspective_expected_area_prevents_upper_belt_false_alarms() -> None:
    """Perspective-adjusted baseline predicts smaller expected area higher up the conveyor."""
    calibrator = AnomalyBaselineCalibrator(warmup_count=3, min_observations=5)
    # Simulate 3 bags travelling from lower belt (cy=270, area=17000) to upper belt (cy=160, area=6000)
    for tid in (1, 2, 3):
        lower = Track(track_id=tid, x1=100.0, y1=220.0, x2=270.0, y2=320.0, confidence=0.9, age=5)
        upper = Track(track_id=tid, x1=200.0, y1=130.0, x2=300.0, y2=190.0, confidence=0.9, age=10)
        calibrator.update([lower])
        calibrator.update([upper])

    assert calibrator.is_calibrated
    assert calibrator.expected_area_at(270.0) > calibrator.expected_area_at(160.0) * 2.0

    size_det = AbnormalSizeAnomalyDetector(calibrator=calibrator, min_size_ratio=0.35)
    normal_upper_bag = Track(
        track_id=99, x1=200.0, y1=130.0, x2=300.0, y2=190.0, confidence=0.9, age=10
    )
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    assert size_det.check(50, 2.0, [], [normal_upper_bag], dummy) == []


def test_jam_detector_uses_true_per_frame_speed_and_dynamic_fps() -> None:
    """Jam detector does not divide velocity_vector by 4 and adapts frame count to video FPS."""
    detector = ConveyorJamAnomalyDetector(jam_duration_sec=1.0, speed_threshold_px_per_sec=20.0)
    detector.configure(fps=10.0)
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)

    # Moving at 3 px/frame * 10 fps = 30 px/sec (> 20 px/sec) -> must NOT trigger a jam.
    # (Previously divided by 4 -> 7.5 px/sec, which falsely triggered a jam.)
    moving_events = []
    for f in range(15):
        cx = 200.0 + f * 3.0
        history = [(cx - 3.0 * i, 200.0) for i in range(6, 0, -1)]
        track = Track(
            track_id=1,
            x1=cx - 40.0,
            y1=160.0,
            x2=cx + 40.0,
            y2=240.0,
            confidence=0.9,
            age=10 + f,
            history=history,
        )
        moving_events.extend(detector.check(f, f * 0.1, [], [track], dummy))
    assert moving_events == []


def test_reverse_detector_triggers_at_realistic_belt_speed() -> None:
    """Reverse motion detector triggers on realistic ~3 px/frame reverse conveyor velocity."""
    detector = ReverseMotionAnomalyDetector(expected_dx=0.0, expected_dy=-1.0)
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)

    # Moving downward at 3 px/frame (opposite to expected upward flow)
    history = [(300.0, 150.0 + i * 3.0) for i in range(6)]
    cx, cy = 300.0, 150.0 + 6 * 3.0
    track = Track(
        track_id=5,
        x1=cx - 30.0,
        y1=cy - 20.0,
        x2=cx + 30.0,
        y2=cy + 20.0,
        confidence=0.9,
        age=10,
        history=history,
    )
    events = detector.check(10, 0.4, [], [track], dummy)
    assert len(events) == 1
    assert events[0]["type"] == AnomalyType.REVERSE_MOTION

    # Single-frame jitter on a forward-moving track and uncalibrated axis must not alert
    detector.reset()
    assert detector.check(10, 0.4, [], [track], dummy, axis_calibrated=False) == []

    fwd_with_jitter = Track(
        track_id=6,
        x1=270.0,
        y1=132.0,
        x2=330.0,
        y2=172.0,
        confidence=0.9,
        age=10,
        # Moving steadily upward (y: 180 -> 150) with a 2px downward jitter on the last frame
        history=[
            (300.0, 180.0),
            (300.0, 174.0),
            (300.0, 168.0),
            (300.0, 162.0),
            (300.0, 156.0),
            (300.0, 150.0),
        ],
    )
    assert detector.check(11, 0.44, [], [fwd_with_jitter], dummy, axis_calibrated=True) == []


def test_video_source_detector_respects_freeze_diff_threshold_and_fps() -> None:
    """VideoSourceAnomalyDetector honors configured freeze_diff_threshold and FPS."""
    from src.cv.anomalies.video_source import VideoSourceAnomalyDetector

    detector = VideoSourceAnomalyDetector(freeze_duration_sec=0.5, freeze_diff_threshold=0.80)
    detector.configure(fps=10.0)  # 5 identical frames required

    base = np.full((120, 160, 3), 100, dtype=np.uint8)
    # Slight compression-like flicker (mean absdiff = 0.5 < 0.80, previously missed at 0.05)
    events = []
    for f in range(7):
        frame = base.copy()
        if f % 2 == 1:
            frame[:60, :, :] = 101  # mean diff across frame = 0.5
        events.extend(detector.check(f, f * 0.1, [], [], frame))

    freeze_events = [e for e in events if "freeze" in e["description"].lower()]
    assert len(freeze_events) == 1


def test_calibrator_and_size_detectors_scale_for_1080p() -> None:
    """Anomaly zones and area baselines scale automatically to 1920x1080 frames."""
    calibrator = AnomalyBaselineCalibrator(warmup_count=2, min_observations=5)
    calibrator.configure_frame_size(height=1080, width=1920)
    assert calibrator.zone_y_min > 400.0
    assert calibrator.zone_y_max > 800.0

    # Two normal 1080p bags around cy=600, area=90,000 (3x linear = 9x area of 640x360)
    b1 = Track(track_id=1, x1=400.0, y1=450.0, x2=700.0, y2=750.0, confidence=0.95, age=6)
    b2 = Track(track_id=2, x1=500.0, y1=450.0, x2=800.0, y2=750.0, confidence=0.95, age=6)
    calibrator.update([b1, b2])
    assert calibrator.is_calibrated

    hd_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlap_det = BagOverlapAnomalyDetector(calibrator=calibrator, area_ratio_threshold=1.8)
    size_det = AbnormalSizeAnomalyDetector(calibrator=calibrator, min_size_ratio=0.35)

    big_bag = Track(track_id=3, x1=300.0, y1=400.0, x2=800.0, y2=800.0, confidence=0.95, age=6)
    tiny_bag = Track(track_id=4, x1=600.0, y1=560.0, x2=720.0, y2=660.0, confidence=0.9, age=6)
    assert len(overlap_det.check(20, 1.0, [], [big_bag], hd_frame)) == 1
    assert len(size_det.check(21, 1.04, [], [tiny_bag], hd_frame)) == 1


def test_calibrator_stops_growing_memory_after_calibration() -> None:
    """Once calibrated, AnomalyBaselineCalibrator does not accumulate unbounded history."""
    calibrator = AnomalyBaselineCalibrator(warmup_count=2, min_observations=5)
    b1 = Track(track_id=1, x1=150.0, y1=160.0, x2=250.0, y2=260.0, confidence=0.95, age=6)
    b2 = Track(track_id=2, x1=160.0, y1=160.0, x2=260.0, y2=260.0, confidence=0.95, age=6)
    calibrator.update([b1, b2])
    assert calibrator.is_calibrated
    count_after_warmup = len(calibrator.observed_areas)

    for tid in range(3, 50):
        extra = Track(track_id=tid, x1=150.0, y1=160.0, x2=250.0, y2=260.0, confidence=0.95, age=10)
        calibrator.update([extra])
    assert len(calibrator.observed_areas) == count_after_warmup
    assert len(calibrator._seen_track_samples) == 2


def test_anomaly_detectors_resist_single_frame_detection_flicker() -> None:
    """A 1-frame track disappearance must not cause duplicate alerts on the next frame."""
    from src.cv.anomalies.confidence_dip import ConfidenceDipAnomalyDetector

    calibrator = AnomalyBaselineCalibrator(warmup_count=1)
    calibrator.median_area = 10000.0
    calibrator._is_calibrated = True
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)

    overlap_det = BagOverlapAnomalyDetector(calibrator=calibrator, area_ratio_threshold=1.8)
    size_det = AbnormalSizeAnomalyDetector(calibrator=calibrator, min_size_ratio=0.35)
    conf_det = ConfidenceDipAnomalyDetector(confidence_dip_threshold=0.25)
    jam_det = ConveyorJamAnomalyDetector(
        jam_duration_sec=0.5, speed_threshold_px_per_sec=2.0, fps=10.0
    )

    big = Track(track_id=1, x1=100.0, y1=150.0, x2=350.0, y2=250.0, confidence=0.9, age=6)
    tiny = Track(track_id=2, x1=200.0, y1=180.0, x2=240.0, y2=220.0, confidence=0.9, age=6)
    low_c = Track(track_id=3, x1=200.0, y1=180.0, x2=280.0, y2=260.0, confidence=0.20, age=6)
    jammed = Track(
        track_id=4,
        x1=200.0,
        y1=180.0,
        x2=280.0,
        y2=260.0,
        confidence=0.9,
        age=10,
        history=[(240.0, 220.0)] * 10,
    )

    assert len(overlap_det.check(1, 0.1, [], [big], dummy, alive_track_ids={1})) == 1
    assert overlap_det.check(2, 0.2, [], [], dummy, alive_track_ids={1}) == []
    assert overlap_det.check(3, 0.3, [], [big], dummy, alive_track_ids={1}) == []

    assert len(size_det.check(1, 0.1, [], [tiny], dummy)) == 1
    assert size_det.check(2, 0.2, [], [], dummy) == []
    assert size_det.check(3, 0.3, [], [tiny], dummy) == []

    assert len(conf_det.check(1, 0.1, [], [low_c], dummy)) == 1
    assert conf_det.check(2, 0.2, [], [], dummy) == []
    assert conf_det.check(3, 0.3, [], [low_c], dummy) == []

    jam_events = []
    for f in range(12):
        # Drop frame 7 to simulate 1-frame flicker after jam already triggered
        frame_tracks = [] if f == 7 else [jammed]
        jam_events.extend(jam_det.check(f, f * 0.1, [], frame_tracks, dummy, alive_track_ids={4}))
    assert len(jam_events) == 1
