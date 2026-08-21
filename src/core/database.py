"""Async SQLite database manager using aiosqlite for persistent task and anomaly state."""

import contextlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from config.settings import get_settings


class DatabaseManager:
    """Async SQLite Database wrapper managing tasks and anomaly event persistence."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path else settings.DB_PATH

    async def init_db(self) -> None:
        """Create database tables and indices if they do not exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    output_path TEXT,
                    status TEXT NOT NULL,
                    progress_percent REAL DEFAULT 0.0,
                    current_frame INTEGER DEFAULT 0,
                    total_frames INTEGER DEFAULT 0,
                    fps REAL DEFAULT 0.0,
                    bag_count INTEGER DEFAULT 0,
                    anomalies_count INTEGER DEFAULT 0,
                    truck_batches_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                """
            )
            with contextlib.suppress(Exception):
                await db.execute("ALTER TABLE tasks ADD COLUMN truck_batches_json TEXT;")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS anomalies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    track_id INTEGER,
                    bbox_json TEXT,
                    description TEXT NOT NULL,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks (id) ON DELETE CASCADE
                );
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_anomalies_task_id ON anomalies (task_id);"
            )
            await db.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks (status);")
            await db.commit()

    async def create_task(
        self,
        task_id: str,
        filename: str,
        input_path: str,
        output_path: str,
    ) -> dict[str, Any]:
        """Insert a newly queued task."""
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO tasks (
                    id, filename, input_path, output_path, status,
                    progress_percent, current_frame, total_frames, fps,
                    bag_count, anomalies_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0.0, 0, 0, 0.0, 0, 0, ?, ?);
                """,
                (task_id, filename, input_path, output_path, "QUEUED", now, now),
            )
            await db.commit()
        return await self.get_task(task_id)  # type: ignore[return-value]

    async def update_task_progress(
        self,
        task_id: str,
        current_frame: int,
        total_frames: int,
        fps: float,
        bag_count: int,
        anomalies_count: int,
    ) -> None:
        """Update live progress and metrics of a running task."""
        progress = (current_frame / max(1, total_frames)) * 100.0
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE tasks
                SET status = 'PROCESSING',
                    progress_percent = ?,
                    current_frame = ?,
                    total_frames = ?,
                    fps = ?,
                    bag_count = ?,
                    anomalies_count = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (
                    progress,
                    current_frame,
                    total_frames,
                    fps,
                    bag_count,
                    anomalies_count,
                    now,
                    task_id,
                ),
            )
            await db.commit()

    async def complete_task(
        self,
        task_id: str,
        bag_count: int,
        anomalies_count: int,
        total_frames: int,
        average_fps: float,
        truck_batches: list[dict[str, Any]] | None = None,
    ) -> None:
        """Mark task as successfully completed with truck loading batches."""
        now = datetime.now(timezone.utc).isoformat()
        trucks_json = json.dumps(truck_batches) if truck_batches else None
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE tasks
                SET status = 'COMPLETED',
                    progress_percent = 100.0,
                    current_frame = total_frames,
                    total_frames = ?,
                    fps = ?,
                    bag_count = ?,
                    anomalies_count = ?,
                    truck_batches_json = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?;
                """,
                (
                    total_frames,
                    average_fps,
                    bag_count,
                    anomalies_count,
                    trucks_json,
                    now,
                    now,
                    task_id,
                ),
            )
            await db.commit()

    async def fail_task(self, task_id: str, error_message: str) -> None:
        """Mark task as failed with an error message."""
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE tasks
                SET status = 'FAILED',
                    error_message = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?;
                """,
                (error_message, now, now, task_id),
            )
            await db.commit()

    async def insert_anomalies(self, task_id: str, anomalies: list[dict[str, Any]]) -> None:
        """Insert batch of detected anomaly events."""
        if not anomalies:
            return
        now = datetime.now(timezone.utc).isoformat()

        def _clean_enum_str(val: Any) -> str:
            if hasattr(val, "value"):
                return str(val.value).lower()
            s = str(val).lower()
            if s.startswith("anomalytype.") or s.startswith("anomalyseverity."):
                return s.split(".", 1)[1].lower()
            return s

        rows = [
            (
                task_id,
                _clean_enum_str(a.get("type", "conveyor_jam")),
                _clean_enum_str(a.get("severity", "info")),
                float(a.get("timestamp_sec", 0.0)),
                int(a.get("frame_idx", 0)),
                a.get("track_id"),
                json.dumps(a.get("bbox")),
                str(a.get("description", "")),
                json.dumps(a.get("metrics", {})),
                now,
            )
            for a in anomalies
        ]
        async with aiosqlite.connect(self.db_path) as db:
            await db.executemany(
                """
                INSERT INTO anomalies (
                    task_id, type, severity, timestamp_sec, frame_idx,
                    track_id, bbox_json, description, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
            await db.commit()

    async def get_task(self, task_id: str) -> dict[str, Any] | None:
        """Retrieve single task by ID."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM tasks WHERE id = ?;", (task_id,)) as cursor:
                row = await cursor.fetchone()
                return dict(row) if row else None

    async def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        """List most recent tasks."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?;", (limit,)
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(r) for r in rows]

    async def get_anomalies_for_task(self, task_id: str) -> list[dict[str, Any]]:
        """Retrieve all recorded anomalies for a given task."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM anomalies WHERE task_id = ? ORDER BY frame_idx ASC;",
                (task_id,),
            ) as cursor:
                rows = await cursor.fetchall()
                results: list[dict[str, Any]] = []
                for r in rows:
                    item = dict(r)
                    item["bbox"] = json.loads(item["bbox_json"]) if item["bbox_json"] else None
                    item["metrics"] = (
                        json.loads(item["metrics_json"]) if item["metrics_json"] else {}
                    )
                    # Normalize string enum representations if stored with prefix
                    raw_type = str(item.get("type", "")).lower()
                    if "anomalytype." in raw_type:
                        raw_type = raw_type.replace("anomalytype.", "")
                    item["type"] = raw_type

                    raw_sev = str(item.get("severity", "")).lower()
                    if "anomalyseverity." in raw_sev:
                        raw_sev = raw_sev.replace("anomalyseverity.", "")
                    item["severity"] = raw_sev

                    results.append(item)
                return results


_db_instance: DatabaseManager | None = None


def get_db() -> DatabaseManager:
    """Singleton getter for DatabaseManager."""
    global _db_instance
    if _db_instance is None:
        _db_instance = DatabaseManager()
    return _db_instance
