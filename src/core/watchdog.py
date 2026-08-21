"""Startup watchdog service to recover orphaned or crashed processing tasks."""

import logging
from datetime import datetime, timezone

import aiosqlite

from config.settings import get_settings

logger = logging.getLogger(__name__)


async def run_startup_watchdog() -> int:
    """Scan database on application startup for tasks in PROCESSING state and fail/recover them.

    Returns count of recovered orphaned tasks.
    """
    settings = get_settings()
    if not settings.DB_PATH.exists():
        return 0

    now = datetime.now(timezone.utc).isoformat()
    recovered_count = 0

    async with aiosqlite.connect(settings.DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT id, filename FROM tasks WHERE status = 'PROCESSING';"
        ) as cursor:
            orphaned = list(await cursor.fetchall())

        if orphaned:
            logger.warning(
                "Watchdog detected %d orphaned tasks in PROCESSING status. Marking as FAILED.",
                len(orphaned),
            )
            for row in orphaned:
                task_id = row["id"]
                await db.execute(
                    """
                    UPDATE tasks
                    SET status = 'FAILED',
                        error_message = 'Worker process crashed or restarted during video processing',
                        updated_at = ?,
                        completed_at = ?
                    WHERE id = ?;
                    """,
                    (now, now, task_id),
                )
                recovered_count += 1

            await db.commit()

    return recovered_count
