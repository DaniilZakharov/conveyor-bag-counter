"""WebSocket manager for real-time task progress and anomaly streaming."""

import json
import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)


async def _broadcast(sockets: set[WebSocket], payload: str) -> None:
    dead: set[WebSocket] = set()
    for ws in list(sockets):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    sockets.difference_update(dead)


class WebSocketConnectionManager:
    """Manages active WebSocket client connections and broadcasts updates."""

    def __init__(self) -> None:
        self.active_connections: dict[str, set[WebSocket]] = {}
        self.global_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket, task_id: str | None = None) -> None:
        """Accept connection and register under task_id or global channel."""
        await websocket.accept()
        if task_id:
            self.active_connections.setdefault(task_id, set()).add(websocket)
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
        """Broadcast payload to task watchers and global dashboard listeners."""
        payload = json.dumps(message)
        task_sockets = self.active_connections.get(task_id)
        if task_sockets is not None:
            await _broadcast(task_sockets, payload)
            if not task_sockets:
                self.active_connections.pop(task_id, None)
        await _broadcast(self.global_connections, payload)


_ws_manager_instance: WebSocketConnectionManager | None = None


def get_ws_manager() -> WebSocketConnectionManager:
    """Singleton getter for WebSocketConnectionManager."""
    global _ws_manager_instance
    if _ws_manager_instance is None:
        _ws_manager_instance = WebSocketConnectionManager()
    return _ws_manager_instance
