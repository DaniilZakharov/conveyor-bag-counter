"""Startup watchdog service to recover orphaned or crashed processing tasks."""

import logging
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite

from config.settings import get_settings

logger = logging.getLogger(__name__)


async def run_startup_watchdog(db_path: Path | None = None) -> int:
    """Scan database on startup for orphaned PROCESSING/QUEUED tasks and mark them FAILED.

    Because the multiprocessing task queue lives in memory, queued items are also lost
    when the server restarts and would otherwise remain stuck in QUEUED forever.
    """
    target_db = db_path if db_path is not None else get_settings().DB_PATH
    if not target_db.exists():
        return 0

    now = datetime.now(timezone.utc).isoformat()
    recovered_count = 0

    async with aiosqlite.connect(target_db) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT id, filename, status FROM tasks WHERE status IN ('PROCESSING', 'QUEUED');"
        ) as cursor:
            orphaned = list(await cursor.fetchall())

        if orphaned:
            logger.warning(
                "Watchdog detected %d orphaned tasks in PROCESSING/QUEUED status. Marking as FAILED.",
                len(orphaned),
            )
            for row in orphaned:
                task_id = row["id"]
                prev_status = row["status"]
                reason = (
                    "Worker process crashed or restarted during video processing"
                    if prev_status == "PROCESSING"
                    else "Server restarted before queued task started processing"
                )
                await db.execute(
                    """
                    UPDATE tasks
                    SET status = 'FAILED',
                        error_message = ?,
                        updated_at = ?,
                        completed_at = ?
                    WHERE id = ?;
                    """,
                    (reason, now, now, task_id),
                )
                recovered_count += 1

            await db.commit()

    return recovered_count
