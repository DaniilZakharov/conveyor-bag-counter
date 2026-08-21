"""Robust line-crossing counter with segment-intersection geometry, direction-aware
hysteresis, and ConveyorState gating.

Design principles
-----------------
* Crossing detection uses **exact segment intersection** (prev_pos → curr_pos vs line),
  not fragile cross-product threshold comparisons.
* Crossing **direction** is determined from the sign of the cross-product of the
  movement vector against the line vector — no magic numbers, fully geometry-derived.
* Per-direction cooldowns prevent rapid re-counting while allowing the same track
  to be counted once forward and once reverse within a single session.
* ConveyorState gating: when the conveyor is in REVERSE, new FORWARD crossings are
  suppressed (and vice-versa for IDLE ambiguity), eliminating phantom +1 events.
* A minimum displacement guard (`min_displacement_px`) prevents near-stationary
  noise from triggering events.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from src.cv.base import BaseCounter, Track

if TYPE_CHECKING:
    from src.cv.debug_logger import DebugLogger

# Optional import — ConveyorState is a str Literal, not a hard dependency
ConveyorState = Literal["FORWARD", "REVERSE", "IDLE"]


class LineZoneCounter(BaseCounter):
    """Counts objects passing through a configured virtual line with bidirectional
    segment-intersection verification and conveyor-state gating."""

    def __init__(
        self,
        start_point: tuple[int, int],
        end_point: tuple[int, int],
        min_track_age: int = 2,
        count_opposite_direction: bool = True,
        min_displacement_px: float = 0.5,
        max_displacement_px: float = 35.0,
        forward_cooldown_sec: float = 1.5,
        reverse_cooldown_sec: float = 0.5,
    ) -> None:
        """Initialise counter.

        Args:
            start_point: Start pixel of the counting line.
            end_point: End pixel of the counting line.
            min_track_age: Ignore tracks younger than this many frames.
            count_opposite_direction: Whether reverse crossings decrement the count.
            min_displacement_px: Minimum pixel movement between frames to consider
                crossing.  Guards against jitter of near-stationary detections.
            max_displacement_px: Maximum instantaneous frame-to-frame movement (px)
                to guard against teleportations and merged-box splits.
            forward_cooldown_sec: Minimum seconds between two FORWARD events for the
                same track (re-crossing guard).
            reverse_cooldown_sec: Minimum seconds between FORWARD and subsequent
                REVERSE event for the same track.  Kept shorter than forward so that
                fast conveyor retraction is not missed.
        """
        self.start_point = start_point
        self.end_point = end_point
        self.min_track_age = min_track_age
        self.count_opposite_direction = count_opposite_direction
        self.min_displacement_px = min_displacement_px
        self.max_displacement_px = max_displacement_px
        self.forward_cooldown_sec = forward_cooldown_sec
        self.reverse_cooldown_sec = reverse_cooldown_sec

        self.total_count: int = 0
        self.forward_count: int = 0
        self.reverse_count: int = 0
        self.counted_forward_ids: set[int] = set()
        self.counted_reverse_ids: set[int] = set()

        # Per-track, per-direction timestamps of last crossing
        self._last_forward_time: dict[int, float] = {}
        self._last_reverse_time: dict[int, float] = {}

        self.track_prev_positions: dict[int, tuple[float, float]] = {}
        self.crossing_events: list[dict[str, Any]] = []

        # Optional debug logger — attach with set_debug_logger()
        self._debug_logger: DebugLogger | None = None
        self._debug_frame_idx: int = 0
        self._debug_timestamp: float = 0.0
        self._debug_conveyor_state: str = "FORWARD"

    # ------------------------------------------------------------------
    # Backwards-compatible property
    # ------------------------------------------------------------------

    def set_debug_logger(self, logger: DebugLogger) -> None:
        """Attach a DebugLogger to record every crossing attempt."""
        self._debug_logger = logger

    @property
    def counted_track_ids(self) -> set[int]:
        """Backwards-compatible set of forward-counted track IDs."""
        return self.counted_forward_ids

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def _cross_product(self, point: tuple[float, float]) -> float:
        """Signed 2-D cross product of (Start→End) × (Start→Point)."""
        x1, y1 = self.start_point
        x2, y2 = self.end_point
        px, py = point
        return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)

    @staticmethod
    def _ccw(
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> bool:
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    def _segments_intersect(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
    ) -> bool:
        """Return True if the movement segment p1→p2 intersects the counting line."""
        a = (float(self.start_point[0]), float(self.start_point[1]))
        b = (float(self.end_point[0]), float(self.end_point[1]))
        c = (float(p1[0]), float(p1[1]))
        d = (float(p2[0]), float(p2[1]))
        ccw = self._ccw
        return (ccw(a, b, c) != ccw(a, b, d)) and (ccw(c, d, a) != ccw(c, d, b))

    def _crossing_direction(
        self,
        prev: tuple[float, float],
        curr: tuple[float, float],
    ) -> str:
        """Determine crossing direction from the sign of the cross-product change.

        Returns ``"FORWARD"`` when the object crosses from the positive side of the
        line to the negative side (i.e. the cross-product goes from ≥ 0 to < 0 —
        moving upward/rightward into the truck).
        Returns ``"REVERSE"`` for the opposite transition.
        """
        d_prev = self._cross_product(prev)
        d_curr = self._cross_product(curr)

        if d_prev >= 0 and d_curr < 0:
            return "FORWARD"
        if d_prev <= 0 and d_curr > 0:
            return "REVERSE"
        # Numerically both on the same side (edge case) — use dominant component
        return "FORWARD" if d_curr < d_prev else "REVERSE"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        tracks: list[Track],
        frame_idx: int,
        timestamp: float,
        conveyor_state: ConveyorState = "FORWARD",
    ) -> tuple[int, list[int]]:
        """Process active tracks and count line crossings.

        Args:
            tracks: Confirmed active tracks from the current frame.
            frame_idx: Current frame index (for event logging).
            timestamp: Current video timestamp in seconds.
            conveyor_state: Current conveyor direction from ConveyorStateDetector.
                ``"FORWARD"`` allows forward counting; ``"REVERSE"`` allows reverse
                counting; ``"IDLE"`` permits both (ambiguous, use history).

        Returns:
            ``(net_loaded_count, newly_counted_track_ids)``
        """
        newly_counted: list[int] = []
        active_ids = {t.track_id for t in tracks}

        # Cache context for debug logging inside nested helpers
        self._debug_frame_idx = frame_idx
        self._debug_timestamp = timestamp
        self._debug_conveyor_state = conveyor_state

        # Purge positions of tracks that have disappeared
        for tid in list(self.track_prev_positions.keys()):
            if tid not in active_ids:
                del self.track_prev_positions[tid]

        for track in tracks:
            tid = track.track_id

            # Skip immature tracks — they haven't built a reliable position history
            if track.age < self.min_track_age:
                self.track_prev_positions[tid] = track.center
                continue

            curr_pos = track.center
            prev_pos = self.track_prev_positions.get(tid)

            if prev_pos is not None:
                # Guard 1: Must move a minimum distance to avoid jitter events
                dx = curr_pos[0] - prev_pos[0]
                dy = curr_pos[1] - prev_pos[1]
                if (dx * dx + dy * dy) ** 0.5 < self.min_displacement_px:
                    self.track_prev_positions[tid] = curr_pos
                    continue

                # Guard 2: Segment intersection (exact geometry)
                if self._segments_intersect(prev_pos, curr_pos):
                    direction = self._crossing_direction(prev_pos, curr_pos)
                    self._process_crossing(
                        track=track,
                        direction=direction,
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        conveyor_state=conveyor_state,
                        newly_counted=newly_counted,
                    )

            self.track_prev_positions[tid] = curr_pos

        return self.total_count, newly_counted

    def _is_physically_valid_crossing(
        self,
        track: Track,
        prev_pos: tuple[float, float],
        curr_pos: tuple[float, float],
        direction: str,
    ) -> tuple[bool, str]:
        """Enforce physical conveyor kinematics: speed limits, persistence, and vector alignment.

        Returns (is_valid, reject_reason). reject_reason is empty string when valid.
        """
        # 1. Kinematic displacement bounds per frame
        dx = curr_pos[0] - prev_pos[0]
        dy = curr_pos[1] - prev_pos[1]
        disp = (dx * dx + dy * dy) ** 0.5
        if disp < self.min_displacement_px:
            return False, f"disp_too_small:{disp:.2f}<{self.min_displacement_px}"
        if disp > self.max_displacement_px:
            return False, f"disp_too_large:{disp:.2f}>{self.max_displacement_px}"

        # 2. Cumulative physical trajectory vector validation
        if len(track.history) >= 4:
            start_pt = track.history[0]
            tot_dx = curr_pos[0] - start_pt[0]
            tot_dy = curr_pos[1] - start_pt[1]
            tot_dist = (tot_dx * tot_dx + tot_dy * tot_dy) ** 0.5
            if tot_dist < 20.0:
                return False, f"tot_dist_too_small:{tot_dist:.2f}<20"

            # Directional vector alignment — only enforced for FORWARD crossings.
            # For REVERSE we skip this guard: a bag that travelled forward first
            # will have a positive tot_dx from history[0], making the guard
            # incorrectly reject legitimate reverses.
            if direction == "FORWARD":
                if tot_dx < -5.0:
                    return False, f"forward_wrong_dx:{tot_dx:.2f}<-5"
                if tot_dy > 5.0:
                    return False, f"forward_wrong_dy:{tot_dy:.2f}>5"

        return True, ""

    # ------------------------------------------------------------------
    # Private crossing handler
    # ------------------------------------------------------------------

    def _process_crossing(
        self,
        track: Track,
        direction: str,
        frame_idx: int,
        timestamp: float,
        conveyor_state: ConveyorState,
        newly_counted: list[int],
    ) -> None:
        """Apply counting rules for a detected crossing event."""
        prev_pos = self.track_prev_positions.get(track.track_id)
        if prev_pos is not None:
            valid, reject_reason = self._is_physically_valid_crossing(
                track, prev_pos, track.center, direction
            )
            if not valid:
                if self._debug_logger is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=self._debug_logger._tracks_writer
                        and 0
                        or 0,  # seq_id resolved below
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason=reject_reason,
                        prev_pos=prev_pos,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(track.track_id),
                        last_rev_time=self._last_reverse_time.get(track.track_id),
                    )
                return

        tid = track.track_id
        _prev = self.track_prev_positions.get(tid)

        if direction == "FORWARD":
            # Suppress forward crossings when we know the conveyor is running in reverse
            if conveyor_state == "REVERSE":
                if self._debug_logger is not None and _prev is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=tid,
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason="conveyor_state==REVERSE",
                        prev_pos=_prev,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(tid),
                        last_rev_time=self._last_reverse_time.get(tid),
                    )
                return

            last_fwd = self._last_forward_time.get(tid, -self.forward_cooldown_sec - 1.0)
            if timestamp - last_fwd < self.forward_cooldown_sec:
                if self._debug_logger is not None and _prev is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=tid,
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason=f"fwd_cooldown:{timestamp - last_fwd:.3f}s<{self.forward_cooldown_sec}s",
                        prev_pos=_prev,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(tid),
                        last_rev_time=self._last_reverse_time.get(tid),
                    )
                return  # Cooldown — same track re-crossing too quickly
            if tid in self.counted_forward_ids:
                if self._debug_logger is not None and _prev is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=tid,
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason="already_counted_forward",
                        prev_pos=_prev,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(tid),
                        last_rev_time=self._last_reverse_time.get(tid),
                    )
                return  # Already counted forward for this session

            self.forward_count += 1
            self.total_count += 1
            self.counted_forward_ids.add(tid)
            self.counted_reverse_ids.discard(tid)
            self._last_forward_time[tid] = timestamp
            track.is_counted = True
            newly_counted.append(tid)

            if self._debug_logger is not None and _prev is not None:
                self._debug_logger.log_crossing_attempt(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp,
                    track=track,
                    seq_id=tid,
                    direction=direction,
                    conveyor_state=conveyor_state,
                    result="ACCEPTED",
                    reject_reason="",
                    prev_pos=_prev,
                    curr_pos=track.center,
                    last_fwd_time=self._last_forward_time.get(tid),
                    last_rev_time=self._last_reverse_time.get(tid),
                )

            self.crossing_events.append(
                {
                    "direction": "FORWARD",
                    "track_id": tid,
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp, 2),
                    "total_count": self.total_count,
                    "center": track.center,
                    "conveyor_state": conveyor_state,
                }
            )

        elif direction == "REVERSE" and self.count_opposite_direction:
            # Suppress reverse crossings when the conveyor is confirmed FORWARD —
            # symmetric to the forward suppression during REVERSE state.
            if conveyor_state == "FORWARD":
                if self._debug_logger is not None and _prev is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=tid,
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason="conveyor_state==FORWARD",
                        prev_pos=_prev,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(tid),
                        last_rev_time=self._last_reverse_time.get(tid),
                    )
                return

            last_rev = self._last_reverse_time.get(tid, -self.reverse_cooldown_sec - 1.0)
            if timestamp - last_rev < self.reverse_cooldown_sec:
                if self._debug_logger is not None and _prev is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=tid,
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason=f"rev_cooldown:{timestamp - last_rev:.3f}s<{self.reverse_cooldown_sec}s",
                        prev_pos=_prev,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(tid),
                        last_rev_time=self._last_reverse_time.get(tid),
                    )
                return  # Cooldown for this direction
            if tid in self.counted_reverse_ids:
                if self._debug_logger is not None and _prev is not None:
                    self._debug_logger.log_crossing_attempt(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp,
                        track=track,
                        seq_id=tid,
                        direction=direction,
                        conveyor_state=conveyor_state,
                        result="REJECTED",
                        reject_reason="already_counted_reverse",
                        prev_pos=_prev,
                        curr_pos=track.center,
                        last_fwd_time=self._last_forward_time.get(tid),
                        last_rev_time=self._last_reverse_time.get(tid),
                    )
                return  # Already subtracted this track

            self.reverse_count += 1
            self.total_count = max(0, self.total_count - 1)
            self.counted_reverse_ids.add(tid)
            self.counted_forward_ids.discard(tid)
            self._last_reverse_time[tid] = timestamp
            track.is_counted = False
            newly_counted.append(tid)

            if self._debug_logger is not None and _prev is not None:
                self._debug_logger.log_crossing_attempt(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp,
                    track=track,
                    seq_id=tid,
                    direction=direction,
                    conveyor_state=conveyor_state,
                    result="ACCEPTED",
                    reject_reason="",
                    prev_pos=_prev,
                    curr_pos=track.center,
                    last_fwd_time=self._last_forward_time.get(tid),
                    last_rev_time=self._last_reverse_time.get(tid),
                )

            self.crossing_events.append(
                {
                    "direction": "REVERSE",
                    "track_id": tid,
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp, 2),
                    "total_count": self.total_count,
                    "center": track.center,
                    "conveyor_state": conveyor_state,
                }
            )

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset all counter state."""
        self.total_count = 0
        self.forward_count = 0
        self.reverse_count = 0
        self.counted_forward_ids.clear()
        self.counted_reverse_ids.clear()
        self._last_forward_time.clear()
        self._last_reverse_time.clear()
        self.track_prev_positions.clear()
        self.crossing_events.clear()
