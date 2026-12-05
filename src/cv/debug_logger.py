"""CSV debug sink for diagnosing tracker/counter issues (enabled with DEBUG_CV=1).

Writes ``debug_tracks.csv`` (per-frame state of every active track) and
``debug_crossings.csv`` (every crossing attempt with its rejection reason).
"""

import csv
import math
from pathlib import Path
from typing import Any, TextIO

from src.cv.base import Track

_TRACK_COLUMNS = [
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
_CROSSING_COLUMNS = [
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


def _fmt(value: float | None, digits: int = 3) -> float | str:
    return "N/A" if value is None else round(value, digits)


class DebugLogger:
    """Lightweight single-process CSV debug sink.

    ``seq_id_map`` is the tracker's live internal-id -> sequential bag number mapping,
    so logged ``seq_id`` values match the "Bag #N" labels in the annotated video.
    """

    def __init__(self, output_dir: Path | str, seq_id_map: dict[int, int] | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seq_id_map = seq_id_map if seq_id_map is not None else {}
        self._files: list[TextIO] = []
        self._tracks_writer = self._open("debug_tracks.csv", _TRACK_COLUMNS)
        self._crossings_writer = self._open("debug_crossings.csv", _CROSSING_COLUMNS)

    def _open(self, name: str, header: list[str]) -> Any:  # csv writer type is private
        f = open(self.output_dir / name, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._files.append(f)
        writer = csv.writer(f)
        writer.writerow(header)
        return writer

    def _seq_id(self, track_id: int) -> int:
        return self.seq_id_map.get(track_id, track_id)

    def log_frame(
        self, frame_idx: int, timestamp_sec: float, tracks: list[Track], conveyor_state: str
    ) -> None:
        """Log per-frame track state snapshot."""
        ts = round(timestamp_sec, 3)
        for t in tracks:
            cx, cy = t.center
            coords = [round(v, 1) for v in (cx, cy, t.x1, t.y1, t.x2, t.y2)]
            self._tracks_writer.writerow(
                [frame_idx, ts, t.track_id, self._seq_id(t.track_id), t.age, t.time_since_update]
                + coords
                + [round(t.confidence, 3), int(t.is_counted), len(t.history), conveyor_state]
            )

    def log_crossing_attempt(
        self,
        frame_idx: int,
        timestamp_sec: float,
        track: Track,
        direction: str,
        conveyor_state: str,
        result: str,
        reject_reason: str,
        prev_pos: tuple[float, float],
        last_fwd_time: float | None = None,
        last_rev_time: float | None = None,
    ) -> None:
        """Log one crossing attempt with full diagnostic context."""
        curr = track.center
        tot_dx = tot_dy = 0.0
        if len(track.history) >= 2:
            tot_dx, tot_dy = curr[0] - track.history[0][0], curr[1] - track.history[0][1]

        def since(t: float | None) -> float | None:
            return None if t is None else timestamp_sec - t

        self._crossings_writer.writerow(
            [frame_idx, round(timestamp_sec, 3), track.track_id, self._seq_id(track.track_id)]
            + [track.age, direction, conveyor_state, result, reject_reason]
            + [round(v, 1) for v in (*prev_pos, *curr)]
            + [round(v, 2) for v in (math.dist(prev_pos, curr), tot_dx, tot_dy)]
            + [round(math.hypot(tot_dx, tot_dy), 2), len(track.history)]
            + [_fmt(last_fwd_time), _fmt(last_rev_time)]
            + [_fmt(since(last_fwd_time)), _fmt(since(last_rev_time))]
        )

    def close(self) -> None:
        """Flush and close all CSV files."""
        for f in self._files:
            f.close()

    def __enter__(self) -> "DebugLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
