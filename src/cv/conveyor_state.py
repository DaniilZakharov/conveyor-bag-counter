"""Adaptive conveyor direction state machine based on aggregate track velocity analysis.

Uses a sliding window of per-frame median velocities and a hysteresis threshold to robustly
detect FORWARD / REVERSE / IDLE conveyor state from pure CV signals — no external sensors needed.
"""

import math
from collections import deque
from statistics import median
from typing import Literal

from src.cv.base import Track

ConveyorState = Literal["FORWARD", "REVERSE", "IDLE"]

# Minimum number of tracks with enough history to make a reliable direction estimate
_MIN_TRACKS_FOR_ESTIMATE = 1
# Minimum displacement (pixels) per velocity sample — filters near-stationary jitter
_MIN_VELOCITY_DISPLACEMENT_PX = 0.7
# Minimum cosine alignment with the calibrated flow axis (~53 deg cone) to cast a vote
_MIN_AXIS_ALIGNMENT_COS = 0.60
# Frames of clear forward motion needed to lock the true belt flow axis
_FLOW_CALIBRATION_SAMPLES = 15
_REF_DIAG = math.hypot(640.0, 360.0)
# Sliding window size (frames) for state voting
_WINDOW_SIZE = 8
# How many frames in a row a new state must dominate before we commit to it (hysteresis)
_HYSTERESIS_FRAMES = 3


class ConveyorStateDetector:
    """Infers global conveyor belt direction from the median velocity of active tracks.

    Direction is evaluated by projecting the median track velocity onto a unit forward
    axis. When configured via :meth:`set_line_normal`, the detector starts with the
    counting line normal and automatically refines the true belt axis from the first
    moving tracks in the forward half-plane, supporting diagonal, horizontal, and
    vertical conveyors without hardcoded image axes.

    Uses a sliding vote window and hysteresis so that a single noisy frame cannot
    flip the state — this prevents phantom count increments/decrements.
    """

    def __init__(
        self,
        forward_dx_sign: float = 1.0,
        forward_dy_sign: float = -1.0,
        hysteresis_frames: int = _HYSTERESIS_FRAMES,
        window_size: int = _WINDOW_SIZE,
    ) -> None:
        """Initialise the state detector.

        Args:
            forward_dx_sign: X component of expected forward conveyor direction vector.
            forward_dy_sign: Y component of expected forward conveyor direction vector.
            hysteresis_frames: Frames of consistent evidence required to change state.
            window_size: Rolling window of frame-level state votes.
        """
        self._fwd_unit: tuple[float, float] = (0.0, -1.0)
        self._line_normal: tuple[float, float] | None = None
        self._flow_vx: list[float] = []
        self._flow_vy: list[float] = []
        self._axis_calibrated: bool = True
        self._dist_scale: float = 1.0
        self.set_forward_direction(forward_dx_sign, forward_dy_sign)
        self._hysteresis = hysteresis_frames

        # Sliding window of frame votes: "FORWARD" | "REVERSE" | "IDLE"
        self._vote_window: deque[ConveyorState] = deque(maxlen=window_size)

        # Committed state with hysteresis
        self._committed_state: ConveyorState = "FORWARD"
        self._pending_state: ConveyorState = "FORWARD"
        self._pending_count: int = 0

    def set_forward_direction(self, dx: float, dy: float) -> None:
        """Explicitly lock the expected forward flow vector (disables auto-calibration)."""
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            self._fwd_unit = (dx / norm, dy / norm)
            self._line_normal = None
            self._axis_calibrated = True

    def set_line_normal(self, nx: float, ny: float) -> None:
        """Set counting line forward normal and enable flow-axis auto-calibration."""
        norm = math.hypot(nx, ny)
        if norm > 1e-6:
            unit = (nx / norm, ny / norm)
            self._line_normal = unit
            self._fwd_unit = unit
            self._flow_vx.clear()
            self._flow_vy.clear()
            self._axis_calibrated = False

    def configure_frame_size(self, height: int, width: int) -> None:
        """Scale velocity noise threshold proportionally to video resolution."""
        if height > 0 and width > 0:
            self._dist_scale = math.hypot(float(width), float(height)) / _REF_DIAG

    @property
    def forward_direction(self) -> tuple[float, float]:
        """Current unit forward flow direction vector."""
        return self._fwd_unit

    @property
    def is_axis_calibrated(self) -> bool:
        """Return True once the belt flow axis is locked (explicit or auto-calibrated)."""
        return self._axis_calibrated

    @property
    def state(self) -> ConveyorState:
        """Current committed conveyor state."""
        return self._committed_state

    def update(self, tracks: list[Track]) -> ConveyorState:
        """Estimate conveyor state from active tracks and update the state machine.

        Args:
            tracks: Active confirmed tracks from the current frame.

        Returns:
            Committed conveyor state after hysteresis.
        """
        frame_vote = self._estimate_frame_state(tracks)
        self._vote_window.append(frame_vote)
        self._apply_hysteresis(frame_vote)
        return self._committed_state

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _estimate_frame_state(self, tracks: list[Track]) -> ConveyorState:
        """Compute a single-frame direction vote from track velocities."""
        min_vel = _MIN_VELOCITY_DISPLACEMENT_PX * self._dist_scale
        vx_list: list[float] = []
        vy_list: list[float] = []

        for t in tracks:
            if t.age < 3:
                continue
            dx, dy = t.velocity_vector
            displacement = math.hypot(dx, dy)
            if displacement < min_vel:
                continue
            vx_list.append(dx)
            vy_list.append(dy)

        if len(vx_list) < _MIN_TRACKS_FOR_ESTIMATE:
            # No moving tracks (belt is empty or all bags are stationary) -> vote IDLE
            return "IDLE"

        med_vx = median(vx_list)
        med_vy = median(vy_list)
        med_speed = math.hypot(med_vx, med_vy)
        if med_speed < 1e-6:
            return self._majority_from_window()

        if (
            not self._axis_calibrated
            and self._line_normal is not None
            and med_speed >= 2.0 * self._dist_scale
        ):
            nx, ny = self._line_normal
            if (med_vx * nx + med_vy * ny) > 0.0:
                self._flow_vx.append(med_vx / med_speed)
                self._flow_vy.append(med_vy / med_speed)
                if len(self._flow_vx) >= _FLOW_CALIBRATION_SAMPLES:
                    ax, ay = median(self._flow_vx), median(self._flow_vy)
                    an = math.hypot(ax, ay)
                    if an > 1e-6:
                        self._fwd_unit = (ax / an, ay / an)
                        self._axis_calibrated = True

        ux, uy = self._fwd_unit
        cos_align = (med_vx * ux + med_vy * uy) / med_speed
        if cos_align >= _MIN_AXIS_ALIGNMENT_COS:
            return "FORWARD"
        if cos_align <= -_MIN_AXIS_ALIGNMENT_COS:
            return "REVERSE"
        # Nearly perpendicular / ambiguous — keep the window-level majority
        return self._majority_from_window()

    def _majority_from_window(self) -> ConveyorState:
        """Return the majority vote from the current sliding window."""
        if not self._vote_window:
            return self._committed_state
        counts: dict[ConveyorState, int] = {"FORWARD": 0, "REVERSE": 0, "IDLE": 0}
        for v in self._vote_window:
            counts[v] += 1
        return max(counts, key=lambda k: counts[k])

    def _apply_hysteresis(self, frame_vote: ConveyorState) -> None:
        """Commit to a new state only after hysteresis_frames of consistent evidence."""
        if frame_vote == self._committed_state:
            # Already in this state — reset pending counter
            self._pending_state = frame_vote
            self._pending_count = 0
            return

        if frame_vote == self._pending_state:
            self._pending_count += 1
            if self._pending_count >= self._hysteresis:
                # Evidence is strong enough — commit to new state
                self._committed_state = self._pending_state
                self._pending_count = 0
        else:
            # New candidate state, start fresh counter
            self._pending_state = frame_vote
            self._pending_count = 1

    def reset(self) -> None:
        """Reset state machine and flow-axis calibration to initial FORWARD assumption."""
        self._vote_window.clear()
        self._committed_state = "FORWARD"
        self._pending_state = "FORWARD"
        self._pending_count = 0
        if self._line_normal is not None:
            self._fwd_unit = self._line_normal
            self._flow_vx.clear()
            self._flow_vy.clear()
            self._axis_calibrated = False
