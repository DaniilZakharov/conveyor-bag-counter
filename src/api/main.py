"""FastAPI application entrypoint with lifecycle management, WebSockets, and static UI."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config.settings import get_settings
from src.api.routers.analytics import router as analytics_router
from src.api.routers.system import router as system_router
from src.api.routers.tasks import router as tasks_router
from src.api.ws_manager import get_ws_manager
from src.core.database import get_db
from src.core.logger import setup_logging
from src.core.task_queue import get_task_queue
from src.core.watchdog import run_startup_watchdog

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize SQLite, recover orphaned tasks, and manage background worker lifecycle."""
    settings = get_settings()
    setup_logging(debug=settings.DEBUG)
    logger.info("Starting %s v%s...", settings.APP_NAME, settings.APP_VERSION)

    await get_db().init_db()
    recovered = await run_startup_watchdog()
    if recovered:
        logger.info("Watchdog recovered %d orphaned tasks.", recovered)

    queue = get_task_queue()
    queue.ws_broadcast_callback = get_ws_manager().broadcast_task_update
    queue.start()
    listener_task = asyncio.create_task(queue.start_result_listener())

    yield

    logger.info("Shutting down background workers...")
    listener_task.cancel()
    queue.stop()
    logger.info("Application shutdown complete.")


async def _serve_websocket(websocket: WebSocket, task_id: str | None) -> None:
    ws_manager = get_ws_manager()
    await ws_manager.connect(websocket, task_id=task_id)
    try:
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        ws_manager.disconnect(websocket, task_id=task_id)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Industrial Conveyor Bag Counting and Anomaly Monitoring System",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in (tasks_router, analytics_router, system_router):
        app.include_router(router)

    @app.websocket("/ws/tasks/{task_id}")
    async def websocket_task_endpoint(websocket: WebSocket, task_id: str) -> None:
        await _serve_websocket(websocket, task_id)

    @app.websocket("/ws/dashboard")
    async def websocket_dashboard_endpoint(websocket: WebSocket) -> None:
        await _serve_websocket(websocket, None)

    @app.get("/health", tags=["Health"], summary="Health check endpoint")
    async def healthcheck() -> dict[str, Any]:
        return {
            "status": "healthy",
            "app_name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "device": settings.resolved_device,
            "detector_backend": settings.resolved_detector_backend,
        }

    static_dir = Path(__file__).resolve().parent.parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_file = static_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse({"message": "Conveyor Bag Counter API is online"})  # type: ignore[return-value]

    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
