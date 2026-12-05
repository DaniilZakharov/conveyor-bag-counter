"""Unit tests for ByteTrack multi-object tracker."""

from src.cv.base import Detection
from src.cv.tracker import ByteTrackTracker


def test_tracker_creation_and_association() -> None:
    """Test tracker initiates track from high confidence detection and maintains ID across frames."""
    tracker = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, match_thresh=0.5)

    det1 = Detection(x1=100.0, y1=100.0, x2=200.0, y2=200.0, confidence=0.9)
    tracks = tracker.update([det1], (360, 640))

    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].age == 1

    # Next frame slightly moved
    det2 = Detection(x1=105.0, y1=105.0, x2=205.0, y2=205.0, confidence=0.88)
    tracks = tracker.update([det2], (360, 640))

    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].age == 2


def test_tracker_kalman_recovery() -> None:
    """Test tracker predicts bounding box through Kalman filter during 1 frame missing detection."""
    tracker = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, match_thresh=0.4, max_time_lost=5)

    det1 = Detection(x1=100.0, y1=100.0, x2=200.0, y2=200.0, confidence=0.9)
    tracker.update([det1], (360, 640))

    # Frame 2: Missed detection (empty)
    tracks_empty = tracker.update([], (360, 640))
    assert len(tracks_empty) == 0  # No active updated tracks

    # Frame 3: Detection reappears near predicted position
    det3 = Detection(x1=102.0, y1=102.0, x2=202.0, y2=202.0, confidence=0.85)
    tracks = tracker.update([det3], (360, 640))

    assert len(tracks) == 1
    assert tracks[0].track_id == 1  # Retains original ID


def test_tracker_reset_clears_sequential_ids() -> None:
    """reset() clears track_to_seq_id and restarts sequential numbering from 1."""
    tracker = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, match_thresh=0.5)
    det = Detection(x1=100.0, y1=100.0, x2=200.0, y2=200.0, confidence=0.9)
    tracker.update([det], (360, 640))
    assert tracker.track_to_seq_id == {1: 1}

    tracker.reset()
    assert tracker.track_to_seq_id == {}
    tracker.update([det], (360, 640))
    assert tracker.track_to_seq_id == {1: 1}


def test_tracker_uses_dynamic_frame_shape_for_hd_video() -> None:
    """Tracks below y=360 survive on 1080p frames; tracks outside frame_shape are pruned."""
    tracker = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, match_thresh=0.5, max_time_lost=2)

    hd_det = Detection(x1=600.0, y1=700.0, x2=900.0, y2=920.0, confidence=0.92)
    tracks = tracker.update([hd_det], (1080, 1920))
    assert len(tracks) == 1
    assert tracks[0].track_id == 1

    # Move further down near bottom of 1080p frame -> still tracked
    hd_det_next = Detection(x1=610.0, y1=740.0, x2=910.0, y2=960.0, confidence=0.91)
    tracks = tracker.update([hd_det_next], (1080, 1920))
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].age == 2

    # Track completely outside frame bounds (y1 > frame_h) is pruned immediately
    out_of_frame = Detection(x1=600.0, y1=1200.0, x2=900.0, y2=1400.0, confidence=0.9)
    tracks_oob = tracker.update([out_of_frame], (1080, 1920))
    assert all(t.y1 <= 1080.0 for t in tracks_oob)


def test_velocity_vector_matches_true_step_when_history_includes_center() -> None:
    """Real ByteTrack tracks append center to history; velocity_vector must not halve speed."""
    tracker = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, match_thresh=0.5)
    for i in range(6):
        det = Detection(
            x1=100.0 + i * 4.0,
            y1=200.0 - i * 2.0,
            x2=180.0 + i * 4.0,
            y2=260.0 - i * 2.0,
            confidence=0.9,
        )
        tracks = tracker.update([det], (360, 640))
    assert len(tracks) == 1
    vx, vy = tracks[0].velocity_vector
    assert abs(vx - 4.0) < 1e-3
    assert abs(vy - (-2.0)) < 1e-3


def test_stage2_low_conf_detection_matches_at_most_one_track() -> None:
    """A single low-confidence detection must not be assigned to two different tracks."""
    tracker = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, match_thresh=0.5)
    d1 = Detection(x1=100.0, y1=100.0, x2=180.0, y2=180.0, confidence=0.9)
    d2 = Detection(x1=110.0, y1=105.0, x2=190.0, y2=185.0, confidence=0.9)
    assert len(tracker.update([d1, d2], (360, 640))) == 2

    low_det = Detection(x1=102.0, y1=102.0, x2=182.0, y2=182.0, confidence=0.30)
    matched = tracker.update([low_det], (360, 640))
    assert len(matched) == 1


def test_tracker_honors_custom_high_thresh_and_clamps_kalman_size() -> None:
    """New tracks follow self.high_thresh, and Kalman predict never outputs inverted boxes."""
    from src.cv.tracker import SimpleKalmanFilter

    tracker = ByteTrackTracker(high_thresh=0.35, low_thresh=0.15, match_thresh=0.5)
    det = Detection(x1=100.0, y1=100.0, x2=180.0, y2=180.0, confidence=0.40)
    tracks = tracker.update([det], (360, 640))
    assert len(tracks) == 1

    kf = SimpleKalmanFilter((100.0, 100.0, 150.0, 150.0))
    kf.state[6] = -10.0  # negative aspect velocity
    kf.state[7] = -100.0  # negative height velocity
    x1, y1, x2, y2 = kf.predict()
    assert x2 > x1 and y2 > y1
