"""WebSocket manager for real-time task progress and anomaly streaming."""

import json
import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class WebSocketConnectionManager:
    """Manages active WebSocket client connections and broadcasts updates."""

    def __init__(self) -> None:
        # Map task_id -> set of active WebSockets
        self.active_connections: dict[str, set[WebSocket]] = {}
        # Global listeners for dashboard
        self.global_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket, task_id: str | None = None) -> None:
        """Accept connection and register under task_id or global channel."""
        await websocket.accept()
        if task_id:
            if task_id not in self.active_connections:
                self.active_connections[task_id] = set()
            self.active_connections[task_id].add(websocket)
        else:
            self.global_connections.add(websocket)
        logger.debug("WebSocket client connected (task_id=%s)", task_id)

    def disconnect(self, websocket: WebSocket, task_id: str | None = None) -> None:
        """Unregister closed WebSocket."""
        if task_id and task_id in self.active_connections:
            self.active_connections[task_id].discard(websocket)
            if not self.active_connections[task_id]:
                del self.active_connections[task_id]
        else:
            self.global_connections.discard(websocket)
        logger.debug("WebSocket client disconnected (task_id=%s)", task_id)

    async def broadcast_task_update(self, task_id: str, message: dict[str, Any]) -> None:
        """Broadcast payload to all clients watching a specific task and global listeners."""
        payload_str = json.dumps(message)

        # 1. Send to task specific watchers
        if task_id in self.active_connections:
            dead_sockets = set()
            for ws in self.active_connections[task_id]:
                try:
                    await ws.send_text(payload_str)
                except Exception:
                    dead_sockets.add(ws)
            for dead in dead_sockets:
                self.active_connections[task_id].discard(dead)

        # 2. Send to global dashboard listeners
        dead_global = set()
        for ws in self.global_connections:
            try:
                await ws.send_text(payload_str)
            except Exception:
                dead_global.add(ws)
        for dead in dead_global:
            self.global_connections.discard(dead)


_ws_manager_instance: WebSocketConnectionManager | None = None


def get_ws_manager() -> WebSocketConnectionManager:
    """Singleton getter for WebSocketConnectionManager."""
    global _ws_manager_instance
    if _ws_manager_instance is None:
        _ws_manager_instance = WebSocketConnectionManager()
    return _ws_manager_instance
