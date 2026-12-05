"""Unit tests for LineZoneCounter and ConveyorStateDetector.

Tests cover:
- Forward crossing (geometry-based segment intersection)
- min_track_age filter
- Bidirectional subtraction (reverse crossing)
- conveyor_state gating (FORWARD suppresses REVERSE and vice versa)
- Reverse without prior forward history (extraction scenario)
- Three bags crossing in reverse — all three should subtract
- No phantom count when new track spawns on line and state is FORWARD
- Per-direction cooldowns
- Reset
- ConveyorStateDetector hysteresis and state transitions
"""

from src.cv.base import Track
from src.cv.conveyor_state import ConveyorStateDetector
from src.cv.counter import LineZoneCounter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LINE_START = (222, 156)
LINE_END = (366, 183)


def make_track(
    tid: int,
    cx: float,
    cy: float,
    age: int = 4,
    history_pts: list[tuple[float, float]] | None = None,
) -> Track:
    """Convenience factory for a centered-positioned track."""
    half = 20.0
    t = Track(
        track_id=tid,
        x1=cx - half,
        y1=cy - half,
        x2=cx + half,
        y2=cy + half,
        confidence=0.85,
        age=age,
        history=history_pts or [(cx, cy)],
    )
    return t


def counter() -> LineZoneCounter:
    return LineZoneCounter(
        start_point=LINE_START,
        end_point=LINE_END,
        min_track_age=2,
        max_displacement_px=250.0,
        forward_cooldown_sec=1.5,
        reverse_cooldown_sec=0.3,
    )


# ---------------------------------------------------------------------------
# Forward crossing
# ---------------------------------------------------------------------------


def test_forward_crossing_counts_once() -> None:
    """A bag crossing the line in the FORWARD direction increments total_count exactly once."""
    c = counter()
    t = make_track(1, cx=250, cy=250, age=4, history_pts=[(250.0, 250.0)])

    # First frame: bag is below the line (large cy → positive cross-product side)
    c.update([t], frame_idx=1, timestamp=0.04, conveyor_state="FORWARD")

    # Second frame: bag has moved above-right of the line
    t.x1, t.y1, t.x2, t.y2 = 310.0, 100.0, 350.0, 140.0
    t.age = 5
    t.history.append(t.center)
    count, newly = c.update([t], frame_idx=2, timestamp=0.08, conveyor_state="FORWARD")

    assert count == 1
    assert t.track_id in newly
    assert t.is_counted is True

    # Third frame: no re-count
    t.x1 -= 5
    t.y1 -= 5
    t.x2 -= 5
    t.y2 -= 5
    t.age = 6
    count2, newly2 = c.update([t], frame_idx=3, timestamp=0.12, conveyor_state="FORWARD")
    assert count2 == 1
    assert newly2 == []


def test_min_track_age_blocks_noisy_tracks() -> None:
    """Tracks younger than min_track_age must not be counted."""
    c = counter()
    t = make_track(99, cx=250, cy=250, age=1, history_pts=[(250.0, 250.0)])
    c.update([t], frame_idx=1, timestamp=0.04, conveyor_state="FORWARD")

    # Move across line but still age < 2
    t.x1, t.y1, t.x2, t.y2 = 310.0, 100.0, 350.0, 140.0
    t.age = 1
    count, newly = c.update([t], frame_idx=2, timestamp=0.08, conveyor_state="FORWARD")
    assert count == 0
    assert newly == []


# ---------------------------------------------------------------------------
# Reverse crossing (the buggy scenarios)
# ---------------------------------------------------------------------------


def test_reverse_after_forward_subtracts() -> None:
    """Bag going forward then crossing back subtracts from the count."""
    c = counter()

    # 1. Forward crossing
    t = make_track(1, cx=250, cy=250, age=4, history_pts=[(250.0, 250.0)])
    c.update([t], frame_idx=1, timestamp=0.04, conveyor_state="FORWARD")
    t.x1, t.y1, t.x2, t.y2 = 310.0, 100.0, 350.0, 140.0
    t.age = 5
    t.history.append(t.center)
    count, _ = c.update([t], frame_idx=2, timestamp=0.08, conveyor_state="FORWARD")
    assert count == 1

    # 2. Reverse crossing — must subtract
    prev_center = t.center
    t.x1, t.y1, t.x2, t.y2 = 230.0, 220.0, 270.0, 260.0
    t.age = 6
    t.history.append(prev_center)
    count, _ = c.update([t], frame_idx=3, timestamp=3.0, conveyor_state="REVERSE")
    assert count == 0
    assert c.reverse_count == 1
    assert t.is_counted is False


def test_reverse_without_forward_history_still_subtracts() -> None:
    """Reverse crossing for a bag with no prior forward crossing should still decrement.

    This covers the extraction scenario where the conveyor reverses and bags that
    were already loaded now cross the line in reverse.
    """
    c = counter()
    # Manually pre-load the counter as if 3 bags were already counted
    c.total_count = 3
    c.forward_count = 3

    # New track appearing on the far side (above the line) — no forward history
    t = make_track(7, cx=320, cy=110, age=4, history_pts=[(320.0, 110.0)])
    c.update([t], frame_idx=1, timestamp=1.0, conveyor_state="REVERSE")

    # Track moves down-left (reverse direction): crosses the line
    prev_center = t.center
    t.x1, t.y1, t.x2, t.y2 = 240.0, 230.0, 280.0, 270.0
    t.age = 5
    t.history.append(prev_center)
    count, _ = c.update([t], frame_idx=2, timestamp=1.1, conveyor_state="REVERSE")

    assert count == 2  # decremented from 3
    assert c.reverse_count == 1


def test_three_bags_all_subtract_on_reverse() -> None:
    """All three bags crossing the line in reverse must each decrement the count.

    This is the primary regression for the '1 of 3' bug observed at 01:55.
    """
    c = counter()
    c.total_count = 3
    c.forward_count = 3

    above_starts = [(310.0, 110.0), (295.0, 125.0), (330.0, 105.0)]
    below_ends = [(235.0, 235.0), (250.0, 245.0), (220.0, 220.0)]

    for i, (start, end) in enumerate(zip(above_starts, below_ends, strict=True)):
        tid = 10 + i
        t = make_track(tid, cx=start[0], cy=start[1], age=4, history_pts=[start])
        c.update([t], frame_idx=2 * i, timestamp=float(i), conveyor_state="REVERSE")

        t.x1, t.y1, t.x2, t.y2 = end[0] - 20, end[1] - 20, end[0] + 20, end[1] + 20
        t.age = 5
        t.history.append(start)
        count, _ = c.update(
            [t], frame_idx=2 * i + 1, timestamp=float(i) + 0.5, conveyor_state="REVERSE"
        )

    assert c.reverse_count == 3
    assert c.total_count == 0


# ---------------------------------------------------------------------------
# ConveyorState gating — phantom prevention
# ---------------------------------------------------------------------------


def test_forward_crossing_blocked_when_conveyor_in_reverse() -> None:
    """A bag crossing in the FORWARD direction while conveyor_state==REVERSE must be ignored.

    This prevents the +1 phantom at 02:17 when the belt pulls back.
    """
    c = counter()
    t = make_track(5, cx=250, cy=250, age=4, history_pts=[(250.0, 250.0)])
    c.update([t], frame_idx=1, timestamp=0.04, conveyor_state="REVERSE")

    # Move across line in forward direction — but state is REVERSE, must not count
    t.x1, t.y1, t.x2, t.y2 = 310.0, 100.0, 350.0, 140.0
    t.age = 5
    t.history.append(t.center)
    count, newly = c.update([t], frame_idx=2, timestamp=0.08, conveyor_state="REVERSE")
    assert count == 0
    assert newly == []


def test_reverse_crossing_decrements_count() -> None:
    """Physical reverse crossing of a bag across the line decrements the count."""
    c = counter()
    c.total_count = 5

    # Bag appears above line
    t = make_track(3, cx=320, cy=110, age=4, history_pts=[(320.0, 110.0)])
    c.update([t], frame_idx=1, timestamp=0.04, conveyor_state="REVERSE")

    # Moves across line in reverse direction (out of truck) -> count decrements to 4
    prev = t.center
    t.x1, t.y1, t.x2, t.y2 = 240.0, 230.0, 280.0, 270.0
    t.age = 5
    t.history.append(prev)
    count, _ = c.update([t], frame_idx=2, timestamp=0.08, conveyor_state="REVERSE")
    assert count == 4
    assert c.reverse_count == 1


# ---------------------------------------------------------------------------
# Cooldown
# ---------------------------------------------------------------------------


def test_reverse_cooldown_prevents_double_subtract() -> None:
    """Same track must not trigger two REVERSE subtracts within reverse_cooldown_sec."""
    c = counter()
    c.total_count = 2

    t = make_track(8, cx=320, cy=110, age=4, history_pts=[(320.0, 110.0)])
    c.update([t], frame_idx=1, timestamp=1.0, conveyor_state="REVERSE")

    # First reverse crossing
    prev = t.center
    t.x1, t.y1, t.x2, t.y2 = 240.0, 230.0, 280.0, 270.0
    t.age = 5
    t.history.append(prev)
    count, _ = c.update([t], frame_idx=2, timestamp=1.1, conveyor_state="REVERSE")
    assert count == 1

    # Immediately attempt to cross again — cooldown not expired
    prev2 = t.center
    t.x1, t.y1, t.x2, t.y2 = 310.0, 100.0, 350.0, 140.0  # move back above
    t.age = 6
    t.history.append(prev2)
    c.update([t], frame_idx=3, timestamp=1.15, conveyor_state="REVERSE")

    prev3 = t.center
    t.x1, t.y1, t.x2, t.y2 = 240.0, 230.0, 280.0, 270.0  # cross again
    t.age = 7
    t.history.append(prev3)
    count2, _ = c.update([t], frame_idx=4, timestamp=1.2, conveyor_state="REVERSE")
    # Should NOT subtract again — already in counted_reverse_ids
    assert count2 == 1


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


def test_counter_reset() -> None:
    c = counter()
    c.total_count = 10
    c.counted_forward_ids.add(1)
    c.counted_reverse_ids.add(2)
    c._last_forward_time[1] = 5.0
    c.reset()
    assert c.total_count == 0
    assert len(c.counted_forward_ids) == 0
    assert len(c.counted_reverse_ids) == 0
    assert len(c._last_forward_time) == 0


# ---------------------------------------------------------------------------
# ConveyorStateDetector
# ---------------------------------------------------------------------------


def _track_with_velocity(tid: int, dx: float, dy: float, age: int = 8) -> Track:
    """Create a track whose velocity_vector will approximate (dx, dy)."""
    # Build history so that velocity_vector computes the desired direction
    t = Track(
        track_id=tid,
        x1=300.0,
        y1=200.0,
        x2=340.0,
        y2=240.0,
        confidence=0.9,
        age=age,
    )
    # Seed history: walk backwards from current to create a consistent delta
    n = 6
    history = []
    for i in range(n, 0, -1):
        history.append((320.0 - dx * i, 220.0 - dy * i))
    t.history = history
    return t


def test_conveyor_state_detects_forward() -> None:
    """When most tracks move up-right (dx>0, dy<0), state should eventually commit to FORWARD."""
    csd = ConveyorStateDetector(hysteresis_frames=3)
    tracks = [_track_with_velocity(i, dx=8.0, dy=-5.0) for i in range(4)]

    for _ in range(10):
        state = csd.update(tracks)

    assert state == "FORWARD"


def test_conveyor_state_detects_reverse() -> None:
    """When most tracks move down-left (dx<0, dy>0), state should commit to REVERSE."""
    csd = ConveyorStateDetector(hysteresis_frames=3)
    tracks = [_track_with_velocity(i, dx=-8.0, dy=5.0) for i in range(4)]

    for _ in range(10):
        state = csd.update(tracks)

    assert state == "REVERSE"


def test_conveyor_state_hysteresis_prevents_flip() -> None:
    """A single frame of reverse signal must NOT immediately flip the state from FORWARD."""
    csd = ConveyorStateDetector(hysteresis_frames=5)
    fwd_tracks = [_track_with_velocity(i, dx=8.0, dy=-5.0) for i in range(4)]
    rev_tracks = [_track_with_velocity(i + 10, dx=-8.0, dy=5.0) for i in range(4)]

    # Establish FORWARD
    for _ in range(10):
        csd.update(fwd_tracks)
    assert csd.state == "FORWARD"

    # One frame of reverse — should NOT flip yet
    csd.update(rev_tracks)
    assert csd.state == "FORWARD"


def test_conveyor_state_reset() -> None:
    csd = ConveyorStateDetector()
    tracks = [_track_with_velocity(i, dx=-8.0, dy=5.0) for i in range(4)]
    for _ in range(15):
        csd.update(tracks)
    assert csd.state == "REVERSE"
    csd.reset()
    assert csd.state == "FORWARD"


def test_small_displacement_rejection_is_logged(tmp_path: object) -> None:
    """Crossings below min_displacement_px are rejected and logged with the mapped seq_id."""
    import csv
    from pathlib import Path

    from src.cv.debug_logger import DebugLogger

    out_dir = Path(str(tmp_path))
    c = LineZoneCounter(start_point=(0, 100), end_point=(200, 100), min_displacement_px=5.0)
    with DebugLogger(out_dir, seq_id_map={7: 42}) as dbg:
        c.set_debug_logger(dbg)
        t = make_track(7, cx=100.0, cy=101.0, age=4, history_pts=[(100.0, 101.0)])
        c.update([t], frame_idx=1, timestamp=0.04, conveyor_state="FORWARD")
        t.y1, t.y2 = 79.0, 119.0  # center moves (100, 101) -> (100, 99), disp=2.0 < 5.0
        t.age = 5
        count, newly = c.update([t], frame_idx=2, timestamp=0.08, conveyor_state="FORWARD")

    assert count == 0
    assert newly == []
    with open(out_dir / "debug_crossings.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["seq_id"] == "42"
    assert rows[0]["result"] == "REJECTED"
    assert rows[0]["reject_reason"].startswith("disp_too_small:")


def test_counter_and_conveyor_state_support_arbitrary_belt_directions() -> None:
    """Counter and ConveyorStateDetector work for top-to-bottom and left-to-right belts."""
    # Top-to-bottom belt: line drawn right-to-left so FORWARD normal points downward (0, +1)
    c_down = LineZoneCounter(
        start_point=(500, 200),
        end_point=(100, 200),
        min_track_age=2,
        max_displacement_px=100.0,
    )
    csd_down = ConveyorStateDetector(hysteresis_frames=2)
    csd_down.set_forward_direction(*c_down.forward_normal)

    down_tracks = [_track_with_velocity(i, dx=0.0, dy=6.0) for i in range(3)]
    for _ in range(5):
        state = csd_down.update(down_tracks)
    assert state == "FORWARD"

    # Bag travels downward across y=200 with 4+ history points
    t = make_track(
        1,
        cx=300.0,
        cy=190.0,
        age=5,
        history_pts=[(300.0, 140.0), (300.0, 155.0), (300.0, 170.0), (300.0, 190.0)],
    )
    c_down.update([t], frame_idx=1, timestamp=0.04, conveyor_state=state)
    t.y1, t.y2 = 195.0, 235.0  # center at (300, 215) -> crosses y=200 downward
    t.age = 6
    t.history.append(t.center)
    total, newly = c_down.update([t], frame_idx=2, timestamp=0.08, conveyor_state=state)
    assert total == 1
    assert newly == [1]
    assert c_down.last_forward_ids == [1]
    assert c_down.last_reverse_ids == []

    # Left-to-right belt: vertical line drawn top-to-bottom so FORWARD normal points right (+1, 0)
    c_right = LineZoneCounter(
        start_point=(300, 50),
        end_point=(300, 300),
        min_track_age=2,
        max_displacement_px=100.0,
    )
    t_lr = make_track(
        2,
        cx=290.0,
        cy=180.0,
        age=5,
        history_pts=[(240.0, 180.0), (255.0, 180.0), (270.0, 180.0), (290.0, 180.0)],
    )
    c_right.update([t_lr], frame_idx=1, timestamp=0.04, conveyor_state="FORWARD")
    t_lr.x1, t_lr.x2 = 295.0, 335.0  # center at (315, 180) -> crosses x=300 rightward
    t_lr.age = 6
    t_lr.history.append(t_lr.center)
    total_lr, _ = c_right.update([t_lr], frame_idx=2, timestamp=0.08, conveyor_state="FORWARD")
    assert total_lr == 1


def test_conveyor_state_auto_calibrates_diagonal_axis_from_horizontal_line() -> None:
    """Horizontal line normal (0, -1) auto-calibrates onto the true diagonal conveyor axis."""
    csd = ConveyorStateDetector(hysteresis_frames=3)
    csd.set_line_normal(0.0, -1.0)

    diag_fwd = [_track_with_velocity(i, dx=4.0, dy=-3.0) for i in range(3)]
    for _ in range(20):
        assert csd.update(diag_fwd) == "FORWARD"

    ux, uy = csd.forward_direction
    assert ux > 0.7 and uy < -0.5

    diag_rev = [_track_with_velocity(i + 10, dx=-4.0, dy=3.0) for i in range(3)]
    for _ in range(5):
        state = csd.update(diag_rev)
    assert state == "REVERSE"


def test_conveyor_state_transitions_to_idle_when_belt_stops_or_empties() -> None:
    """Stationary bags or an empty belt transition the state machine to IDLE after hysteresis."""
    csd = ConveyorStateDetector(hysteresis_frames=3)
    fwd_tracks = [_track_with_velocity(i, dx=6.0, dy=-4.0) for i in range(3)]
    for _ in range(5):
        assert csd.update(fwd_tracks) == "FORWARD"

    stationary = [_track_with_velocity(i, dx=0.0, dy=0.0) for i in range(3)]
    for _ in range(4):
        state = csd.update(stationary)
    assert state == "IDLE"

    # Empty belt also remains IDLE
    assert csd.update([]) == "IDLE"
