"""Adaptive conveyor direction state machine based on aggregate track velocity analysis.

Uses a sliding window of per-frame median velocities and a hysteresis threshold to robustly
detect FORWARD / REVERSE / IDLE conveyor state from pure CV signals — no external sensors needed.
"""

from collections import deque
from statistics import median
from typing import Literal

from src.cv.base import Track

ConveyorState = Literal["FORWARD", "REVERSE", "IDLE"]

# Minimum number of tracks with enough history to make a reliable direction estimate
_MIN_TRACKS_FOR_ESTIMATE = 1
# Minimum displacement (pixels) per velocity sample — filters near-stationary bags
_MIN_VELOCITY_DISPLACEMENT_PX = 1.0
# Sliding window size (frames) for state voting
_WINDOW_SIZE = 8
# How many frames in a row a new state must dominate before we commit to it (hysteresis)
_HYSTERESIS_FRAMES = 3


class ConveyorStateDetector:
    """Infers global conveyor belt direction from the median velocity of active tracks.

    Forward direction is defined as bags moving UP and RIGHT on the image plane
    (dx > 0, dy < 0 in image coordinates).  Reverse is the opposite.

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
            forward_dx_sign: Expected sign of median dx when conveyor is FORWARD (+1 = rightward).
            forward_dy_sign: Expected sign of median dy when conveyor is FORWARD (-1 = upward).
            hysteresis_frames: Frames of consistent evidence required to change state.
            window_size: Rolling window of frame-level state votes.
        """
        # +1 = positive expected direction component, -1 = negative
        self._fwd_dx_sign = forward_dx_sign
        self._fwd_dy_sign = forward_dy_sign
        self._hysteresis = hysteresis_frames

        # Sliding window of frame votes: "FORWARD" | "REVERSE" | "IDLE"
        self._vote_window: deque[ConveyorState] = deque(maxlen=window_size)

        # Committed state with hysteresis
        self._committed_state: ConveyorState = "FORWARD"
        self._pending_state: ConveyorState = "FORWARD"
        self._pending_count: int = 0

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
        # Collect velocity vectors from tracks with sufficient history
        vx_list: list[float] = []
        vy_list: list[float] = []

        for t in tracks:
            if t.age < 3:
                continue
            dx, dy = t.velocity_vector
            displacement = (dx * dx + dy * dy) ** 0.5
            if displacement < _MIN_VELOCITY_DISPLACEMENT_PX:
                continue
            vx_list.append(dx)
            vy_list.append(dy)

        if len(vx_list) < _MIN_TRACKS_FOR_ESTIMATE:
            # Not enough data — return last known committed state (no change)
            return self._committed_state

        med_vx = median(vx_list)
        med_vy = median(vy_list)

        # Both components must agree with the expected forward direction
        # to call FORWARD; both opposite → REVERSE; otherwise IDLE/ambiguous
        dx_forward = (med_vx * self._fwd_dx_sign) > 0
        dy_forward = (med_vy * self._fwd_dy_sign) > 0

        if dx_forward and dy_forward:
            return "FORWARD"
        if not dx_forward and not dy_forward:
            return "REVERSE"
        # Mixed signals — keep the window-level majority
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
        """Reset state machine to initial FORWARD assumption."""
        self._vote_window.clear()
        self._committed_state = "FORWARD"
        self._pending_state = "FORWARD"
        self._pending_count = 0
