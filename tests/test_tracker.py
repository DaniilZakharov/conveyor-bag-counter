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
