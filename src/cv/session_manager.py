"""Truck loading session manager tracking per-vehicle batches and stranded belt bags."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TruckLoadingBatch:
    """Represents a single truck loading cycle."""

    truck_id: int
    start_time_sec: float
    end_time_sec: float = 0.0
    loaded_bags_count: int = 0
    stranded_on_belt_count: int = 0
    is_active: bool = True
    bag_ids_loaded: list[int] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_time_sec - self.start_time_sec)


class TruckSessionManager:
    """Manages truck loading batches, vehicle change detection, and uncompleted bag deductions."""

    def __init__(self, pause_threshold_sec: float = 35.0) -> None:
        self.pause_threshold_sec = pause_threshold_sec
        self.truck_batches: list[TruckLoadingBatch] = []
        self._current_truck_id = 1
        self._last_bag_time: float = 0.0
        self._active_session: TruckLoadingBatch | None = None

    def update(
        self,
        timestamp_sec: float,
        newly_counted_ids: list[int],
        active_tracks_count: int,
        newly_reversed_ids: list[int] | None = None,
    ) -> TruckLoadingBatch:
        """Update loading session state with forward increments and reverse deductions."""
        if self._active_session is None:
            self._active_session = TruckLoadingBatch(
                truck_id=self._current_truck_id,
                start_time_sec=timestamp_sec,
            )
            self.truck_batches.append(self._active_session)

        # Forward crossings increment the loaded count (and split batches after long pauses)
        if newly_counted_ids:
            if (
                self._last_bag_time > 0
                and (timestamp_sec - self._last_bag_time) >= self.pause_threshold_sec
            ):
                # Close previous truck batch
                self._active_session.end_time_sec = self._last_bag_time + 1.0
                self._active_session.is_active = False
                self._active_session.stranded_on_belt_count = max(
                    0, active_tracks_count - len(newly_counted_ids)
                )

                # Start new truck batch
                self._current_truck_id += 1
                self._active_session = TruckLoadingBatch(
                    truck_id=self._current_truck_id,
                    start_time_sec=timestamp_sec,
                )
                self.truck_batches.append(self._active_session)

            self._active_session.loaded_bags_count += len(newly_counted_ids)
            self._active_session.bag_ids_loaded.extend(newly_counted_ids)
            self._last_bag_time = timestamp_sec

        # Reverse crossings subtract from the active truck's loaded count
        if newly_reversed_ids:
            self._active_session.loaded_bags_count = max(
                0, self._active_session.loaded_bags_count - len(newly_reversed_ids)
            )
            for rev_id in newly_reversed_ids:
                if rev_id in self._active_session.bag_ids_loaded:
                    self._active_session.bag_ids_loaded.remove(rev_id)
            self._last_bag_time = timestamp_sec

        self._active_session.end_time_sec = timestamp_sec
        self._active_session.stranded_on_belt_count = active_tracks_count
        return self._active_session

    def finalize(self, total_duration_sec: float) -> list[dict[str, Any]]:
        """Finalize open sessions and produce serialized report."""
        if self._active_session and self._active_session.is_active:
            self._active_session.end_time_sec = total_duration_sec
            self._active_session.is_active = False

        summary: list[dict[str, Any]] = []
        for batch in self.truck_batches:
            if batch.loaded_bags_count > 0 or batch.stranded_on_belt_count > 0:
                summary.append(
                    {
                        "truck_id": batch.truck_id,
                        "start_time_sec": round(batch.start_time_sec, 2),
                        "end_time_sec": round(batch.end_time_sec, 2),
                        "duration_sec": round(batch.duration_sec, 2),
                        "loaded_bags_count": batch.loaded_bags_count,
                        "stranded_on_belt_count": batch.stranded_on_belt_count,
                        "net_loaded": batch.loaded_bags_count,
                    }
                )
        return summary
