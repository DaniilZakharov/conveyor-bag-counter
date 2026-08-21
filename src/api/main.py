"""FastAPI Application entrypoint with lifecycle management, WebSockets, and static UI."""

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
    """Application lifespan context: database init, watchdog, background workers."""
    settings = get_settings()
    setup_logging(debug=settings.DEBUG)
    logger.info("Starting %s v%s...", settings.APP_NAME, settings.APP_VERSION)

    # 1. Initialize SQLite Database
    db = get_db()
    await db.init_db()

    # 2. Run Watchdog for recovering orphaned tasks
    recovered = await run_startup_watchdog()
    if recovered > 0:
        logger.info("Watchdog recovered %d orphaned tasks.", recovered)

    # 3. Start Background Worker Process
    queue = get_task_queue()
    ws_manager = get_ws_manager()
    queue.ws_broadcast_callback = ws_manager.broadcast_task_update
    queue.start()

    # 4. Start Async Result Consumer
    listener_task = asyncio.create_task(queue.start_result_listener())

    yield

    # Shutdown
    logger.info("Shutting down background workers...")
    listener_task.cancel()
    queue.stop()
    logger.info("Application shutdown complete.")


def create_app() -> FastAPI:
    """Factory creating and configuring the FastAPI instance."""
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Industrial Conveyor Bag Counting and Anomaly Monitoring System",
        lifespan=lifespan,
    )

    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include API Routers
    app.include_router(tasks_router)
    app.include_router(analytics_router)
    app.include_router(system_router)

    # WebSocket Endpoints
    @app.websocket("/ws/tasks/{task_id}")
    async def websocket_task_endpoint(websocket: WebSocket, task_id: str) -> None:
        ws_manager = get_ws_manager()
        await ws_manager.connect(websocket, task_id=task_id)
        try:
            while True:
                # Keep connection alive
                await websocket.receive_text()
        except WebSocketDisconnect:
            ws_manager.disconnect(websocket, task_id=task_id)
        except Exception:
            ws_manager.disconnect(websocket, task_id=task_id)

    @app.websocket("/ws/dashboard")
    async def websocket_dashboard_endpoint(websocket: WebSocket) -> None:
        ws_manager = get_ws_manager()
        await ws_manager.connect(websocket, task_id=None)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            ws_manager.disconnect(websocket, task_id=None)
        except Exception:
            ws_manager.disconnect(websocket, task_id=None)

    # Healthcheck endpoint
    @app.get("/health", tags=["Health"], summary="Health check endpoint")
    async def healthcheck() -> dict[str, Any]:
        return {
            "status": "healthy",
            "app_name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "device": settings.resolved_device,
        }

    # Static UI Mounting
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
