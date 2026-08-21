"""Debug CSV logger for diagnosing tracker/counter issues.

Writes three separate CSV files during pipeline processing:
- debug_tracks.csv   — per-frame state of every active track
- debug_crossings.csv — every crossing attempt (accepted and rejected) with rejection reason
- debug_tracker.csv  — track lifecycle events (created, lost, dead, re-id)

Usage:
    from src.cv.debug_logger import DebugLogger
    logger = DebugLogger(output_dir=Path("debug_out"))
    # in pipeline loop:
    logger.log_frame(frame_idx, timestamp_sec, active_tracks, conveyor_state)
    # in counter (patch _process_crossing / _is_physically_valid_crossing):
    logger.log_crossing_attempt(...)
    # in tracker:
    logger.log_tracker_event(...)
    # at the end:
    logger.close()
"""

import csv
from pathlib import Path
from typing import Any

from src.cv.base import Track


class DebugLogger:
    """Lightweight CSV debug sink. Thread-unsafe, single-process only."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # --- tracks per frame ---
        self._tracks_file = open(  # noqa: SIM115
            self.output_dir / "debug_tracks.csv", "w", newline="", encoding="utf-8"
        )
        self._tracks_writer = csv.writer(self._tracks_file)
        self._tracks_writer.writerow(
            [
                "frame_idx",
                "timestamp_sec",
                "track_id",
                "seq_id",
                "age",
                "time_since_update",
                "cx",
                "cy",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence",
                "is_counted",
                "history_len",
                "conveyor_state",
            ]
        )

        # --- crossing attempts ---
        self._crossings_file = open(  # noqa: SIM115
            self.output_dir / "debug_crossings.csv", "w", newline="", encoding="utf-8"
        )
        self._crossings_writer = csv.writer(self._crossings_file)
        self._crossings_writer.writerow(
            [
                "frame_idx",
                "timestamp_sec",
                "track_id",
                "seq_id",
                "age",
                "direction",
                "conveyor_state",
                "result",
                "reject_reason",
                "prev_cx",
                "prev_cy",
                "curr_cx",
                "curr_cy",
                "displacement_px",
                "tot_dx",
                "tot_dy",
                "tot_dist",
                "history_len",
                "last_fwd_time",
                "last_rev_time",
                "timestamp_minus_last_fwd",
                "timestamp_minus_last_rev",
            ]
        )

        # --- tracker lifecycle ---
        self._tracker_file = open(  # noqa: SIM115
            self.output_dir / "debug_tracker.csv", "w", newline="", encoding="utf-8"
        )
        self._tracker_writer = csv.writer(self._tracker_file)
        self._tracker_writer.writerow(
            [
                "frame_idx",
                "timestamp_sec",
                "event",
                "track_id",
                "seq_id",
                "cx",
                "cy",
                "detail",
            ]
        )

    # ------------------------------------------------------------------
    # Public logging methods
    # ------------------------------------------------------------------

    def log_frame(
        self,
        frame_idx: int,
        timestamp_sec: float,
        tracks: list[Track],
        conveyor_state: str,
        seq_id_map: dict[int, int] | None = None,
    ) -> None:
        """Log per-frame track state snapshot."""
        id_map = seq_id_map or {}
        ts = round(timestamp_sec, 3)
        for t in tracks:
            cx, cy = t.center
            self._tracks_writer.writerow(
                [
                    frame_idx,
                    ts,
                    t.track_id,
                    id_map.get(t.track_id, t.track_id),
                    t.age,
                    t.time_since_update,
                    round(cx, 1),
                    round(cy, 1),
                    round(t.x1, 1),
                    round(t.y1, 1),
                    round(t.x2, 1),
                    round(t.y2, 1),
                    round(t.confidence, 3),
                    int(t.is_counted),
                    len(t.history),
                    conveyor_state,
                ]
            )

    def log_crossing_attempt(
        self,
        frame_idx: int,
        timestamp_sec: float,
        track: Track,
        seq_id: int,
        direction: str,
        conveyor_state: str,
        result: str,
        reject_reason: str,
        prev_pos: tuple[float, float],
        curr_pos: tuple[float, float],
        last_fwd_time: float | None = None,
        last_rev_time: float | None = None,
    ) -> None:
        """Log one crossing attempt with full diagnostic context."""
        dx = curr_pos[0] - prev_pos[0]
        dy = curr_pos[1] - prev_pos[1]
        disp = (dx * dx + dy * dy) ** 0.5

        tot_dx, tot_dy, tot_dist = 0.0, 0.0, 0.0
        if len(track.history) >= 2:
            start_pt = track.history[0]
            tot_dx = curr_pos[0] - start_pt[0]
            tot_dy = curr_pos[1] - start_pt[1]
            tot_dist = (tot_dx * tot_dx + tot_dy * tot_dy) ** 0.5

        ts = round(timestamp_sec, 3)
        fwd_delta = round(timestamp_sec - last_fwd_time, 3) if last_fwd_time is not None else "N/A"
        rev_delta = round(timestamp_sec - last_rev_time, 3) if last_rev_time is not None else "N/A"

        self._crossings_writer.writerow(
            [
                frame_idx,
                ts,
                track.track_id,
                seq_id,
                track.age,
                direction,
                conveyor_state,
                result,
                reject_reason,
                round(prev_pos[0], 1),
                round(prev_pos[1], 1),
                round(curr_pos[0], 1),
                round(curr_pos[1], 1),
                round(disp, 2),
                round(tot_dx, 2),
                round(tot_dy, 2),
                round(tot_dist, 2),
                len(track.history),
                round(last_fwd_time, 3) if last_fwd_time is not None else "N/A",
                round(last_rev_time, 3) if last_rev_time is not None else "N/A",
                fwd_delta,
                rev_delta,
            ]
        )

    def log_tracker_event(
        self,
        frame_idx: int,
        timestamp_sec: float,
        event: str,
        track_id: int,
        seq_id: int,
        cx: float,
        cy: float,
        detail: str = "",
    ) -> None:
        """Log a tracker lifecycle event."""
        self._tracker_writer.writerow(
            [
                frame_idx,
                round(timestamp_sec, 3),
                event,
                track_id,
                seq_id,
                round(cx, 1),
                round(cy, 1),
                detail,
            ]
        )

    def close(self) -> None:
        """Flush and close all CSV files."""
        for f in (self._tracks_file, self._crossings_file, self._tracker_file):
            f.flush()
            f.close()

    def __enter__(self) -> "DebugLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
