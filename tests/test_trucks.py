"""Unit tests for TruckSessionManager batch segmentation and deduction logic."""

from src.cv.session_manager import TruckSessionManager


def test_truck_session_single_continuous_batch() -> None:
    manager = TruckSessionManager(pause_threshold_sec=10.0)

    # 10 bags loaded with 2.0s interval
    for i in range(1, 11):
        t = float(i * 2)
        session = manager.update(timestamp_sec=t, newly_counted_ids=[i], active_tracks_count=1)
        assert session.truck_id == 1

    summary = manager.finalize(total_duration_sec=30.0)
    assert len(summary) == 1
    assert summary[0]["truck_id"] == 1
    assert summary[0]["loaded_bags_count"] == 10
    assert summary[0]["net_loaded"] == 10


def test_truck_session_stoppage_and_multi_truck_split() -> None:
    manager = TruckSessionManager(pause_threshold_sec=10.0)

    # Truck 1: Bags 1..5 between 0s and 10s
    for i in range(1, 6):
        manager.update(timestamp_sec=float(i * 2), newly_counted_ids=[i], active_tracks_count=2)

    # Stoppage of 20 seconds (Truck 1 leaves, Truck 2 arrives at t=35s)
    # Next bag arrives at t=35s
    s2 = manager.update(timestamp_sec=35.0, newly_counted_ids=[6], active_tracks_count=3)
    assert s2.truck_id == 2

    # Truck 2: Bags 7..8
    manager.update(timestamp_sec=38.0, newly_counted_ids=[7, 8], active_tracks_count=1)

    summary = manager.finalize(total_duration_sec=45.0)
    assert len(summary) == 2
    assert summary[0]["truck_id"] == 1
    assert summary[0]["loaded_bags_count"] == 5
    assert summary[1]["truck_id"] == 2
    assert summary[1]["loaded_bags_count"] == 3
