"""Line-crossing counter with exact segment-intersection geometry and conveyor-state gating.

* A crossing is detected by intersecting the movement segment (prev -> curr) with the line.
* Direction comes from the sign change of the cross product against the line vector.
* Per-direction cooldowns allow one forward and one reverse event per track.
* Kinematic guards (min/max displacement, trajectory length, forward alignment) and
  ConveyorState gating suppress phantom +1/-1 events.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from src.cv.base import BaseCounter, Track

if TYPE_CHECKING:
    from src.cv.debug_logger import DebugLogger

ConveyorState = Literal["FORWARD", "REVERSE", "IDLE"]
Point = tuple[float, float]
_REF_DIAG = math.hypot(640.0, 360.0)


def _ccw(a: Point, b: Point, c: Point) -> bool:
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def compute_line_forward_normal(
    start_point: tuple[int, int], end_point: tuple[int, int]
) -> tuple[float, float]:
    """Return unit normal pointing toward the FORWARD (negative cross-product) side of the line."""
    lx = float(end_point[0] - start_point[0])
    ly = float(end_point[1] - start_point[1])
    nx, ny = ly, -lx
    norm = math.hypot(nx, ny)
    if norm <= 1e-6:
        return (0.0, -1.0)
    return (nx / norm, ny / norm)


class LineZoneCounter(BaseCounter):
    """Counts tracks crossing a virtual line; reverse crossings decrement the total."""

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
        self.start_point = start_point
        self.end_point = end_point
        self.forward_normal: tuple[float, float] = compute_line_forward_normal(
            start_point, end_point
        )
        self.min_track_age = min_track_age
        self.count_opposite_direction = count_opposite_direction
        self._base_min_displacement_px = min_displacement_px
        self._base_max_displacement_px = max_displacement_px
        self.min_displacement_px = min_displacement_px
        self.max_displacement_px = max_displacement_px
        self._dist_scale = 1.0
        self.forward_cooldown_sec = forward_cooldown_sec
        self.reverse_cooldown_sec = reverse_cooldown_sec

        self.total_count = 0
        self.forward_count = 0
        self.reverse_count = 0
        self.last_forward_ids: list[int] = []
        self.last_reverse_ids: list[int] = []
        self.counted_forward_ids: set[int] = set()
        self.counted_reverse_ids: set[int] = set()
        self._last_forward_time: dict[int, float] = {}
        self._last_reverse_time: dict[int, float] = {}
        self.track_prev_positions: dict[int, Point] = {}
        self.crossing_events: list[dict[str, Any]] = []
        self._debug_logger: DebugLogger | None = None

    def configure_frame_size(self, height: int, width: int) -> None:
        """Scale pixel displacement guards proportionally to video resolution."""
        if height > 0 and width > 0:
            self._dist_scale = math.hypot(float(width), float(height)) / _REF_DIAG
            self.min_displacement_px = self._base_min_displacement_px * self._dist_scale
            self.max_displacement_px = self._base_max_displacement_px * self._dist_scale

    def set_debug_logger(self, logger: DebugLogger) -> None:
        """Attach a DebugLogger to record every crossing attempt."""
        self._debug_logger = logger

    def _side(self, p: Point) -> float:
        """Signed cross product (start -> end) x (start -> p)."""
        (x1, y1), (x2, y2) = self.start_point, self.end_point
        return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)

    def _segments_intersect(self, p1: Point, p2: Point) -> bool:
        a, b = self.start_point, self.end_point
        return _ccw(a, b, p1) != _ccw(a, b, p2) and _ccw(p1, p2, a) != _ccw(p1, p2, b)

    def _crossing_direction(self, prev: Point, curr: Point) -> str:
        """FORWARD when moving towards the negative side of the line (into the truck)."""
        return "FORWARD" if self._side(curr) < self._side(prev) else "REVERSE"

    def update(
        self,
        tracks: list[Track],
        frame_idx: int,
        timestamp: float,
        conveyor_state: ConveyorState = "FORWARD",
    ) -> tuple[int, list[int]]:
        """Process active tracks. Return (net_count, track ids counted or uncounted this frame).

        ``conveyor_state`` gates direction: REVERSE blocks forward events, FORWARD blocks
        reverse events, IDLE permits both.
        """
        newly_counted: list[int] = []
        self.last_forward_ids = []
        self.last_reverse_ids = []
        active_ids = {t.track_id for t in tracks}
        self.track_prev_positions = {
            k: v for k, v in self.track_prev_positions.items() if k in active_ids
        }
        for track in tracks:
            prev, curr = self.track_prev_positions.get(track.track_id), track.center
            if (
                track.age >= self.min_track_age
                and prev is not None
                and self._segments_intersect(prev, curr)
            ):
                direction = self._crossing_direction(prev, curr)
                self._process_crossing(
                    track, prev, direction, frame_idx, timestamp, conveyor_state, newly_counted
                )
            self.track_prev_positions[track.track_id] = curr
        return self.total_count, newly_counted

    def _kinematic_reject_reason(self, track: Track, prev: Point, direction: str) -> str:
        """Speed bounds, trajectory length and forward alignment. Empty string when valid."""
        curr = track.center
        disp = math.dist(prev, curr)
        if disp < self.min_displacement_px:
            return f"disp_too_small:{disp:.2f}<{self.min_displacement_px}"
        if disp > self.max_displacement_px:
            return f"disp_too_large:{disp:.2f}>{self.max_displacement_px}"
        if len(track.history) >= 4:
            tot_dx = curr[0] - track.history[0][0]
            tot_dy = curr[1] - track.history[0][1]
            tot_dist = math.hypot(tot_dx, tot_dy)
            min_tot_dist = 20.0 * self._dist_scale
            if tot_dist < min_tot_dist:
                return f"tot_dist_too_small:{tot_dist:.2f}<{min_tot_dist:.1f}"
            # Alignment is FORWARD-only and projected onto the line's forward normal,
            # so any camera/belt orientation works without hardcoded image axes.
            if direction == "FORWARD":
                ux, uy = self.forward_normal
                fwd_proj = tot_dx * ux + tot_dy * uy
                min_proj = -5.0 * self._dist_scale
                if fwd_proj < min_proj:
                    return f"forward_wrong_dir:{fwd_proj:.2f}<{min_proj:.1f}"
        return ""

    def _process_crossing(
        self,
        track: Track,
        prev: Point,
        direction: str,
        frame_idx: int,
        timestamp: float,
        conveyor_state: ConveyorState,
        newly_counted: list[int],
    ) -> None:
        """Apply gating, cooldown and dedup rules, then update counts."""
        forward = direction == "FORWARD"
        if not forward and not self.count_opposite_direction:
            return

        tid = track.track_id
        last_times = self._last_forward_time if forward else self._last_reverse_time
        counted = self.counted_forward_ids if forward else self.counted_reverse_ids
        cooldown = self.forward_cooldown_sec if forward else self.reverse_cooldown_sec
        since_last = timestamp - last_times.get(tid, -cooldown - 1.0)
        tag = "fwd" if forward else "rev"
        checks = (
            (
                conveyor_state == ("REVERSE" if forward else "FORWARD"),
                f"conveyor_state=={conveyor_state}",
            ),
            (since_last < cooldown, f"{tag}_cooldown:{since_last:.3f}s<{cooldown}s"),
            (tid in counted, f"already_counted_{direction.lower()}"),
        )
        reason = self._kinematic_reject_reason(track, prev, direction) or next(
            (msg for failed, msg in checks if failed), ""
        )

        if not reason:
            if forward:
                self.forward_count += 1
                self.total_count += 1
                self.last_forward_ids.append(tid)
            else:
                self.reverse_count += 1
                self.total_count = max(0, self.total_count - 1)
                self.last_reverse_ids.append(tid)
            counted.add(tid)
            (self.counted_reverse_ids if forward else self.counted_forward_ids).discard(tid)
            last_times[tid] = timestamp
            track.is_counted = forward
            newly_counted.append(tid)
            self.crossing_events.append(
                {
                    "direction": direction,
                    "track_id": tid,
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(timestamp, 2),
                    "total_count": self.total_count,
                    "center": track.center,
                    "conveyor_state": conveyor_state,
                }
            )

        if self._debug_logger is not None:
            self._debug_logger.log_crossing_attempt(
                frame_idx=frame_idx,
                timestamp_sec=timestamp,
                track=track,
                direction=direction,
                conveyor_state=conveyor_state,
                result="REJECTED" if reason else "ACCEPTED",
                reject_reason=reason,
                prev_pos=prev,
                last_fwd_time=self._last_forward_time.get(tid),
                last_rev_time=self._last_reverse_time.get(tid),
            )

    def reset(self) -> None:
        """Reset all counter state."""
        self.total_count = self.forward_count = self.reverse_count = 0
        for container in (
            self.last_forward_ids,
            self.last_reverse_ids,
            self.counted_forward_ids,
            self.counted_reverse_ids,
            self._last_forward_time,
            self._last_reverse_time,
            self.track_prev_positions,
            self.crossing_events,
        ):
            container.clear()
