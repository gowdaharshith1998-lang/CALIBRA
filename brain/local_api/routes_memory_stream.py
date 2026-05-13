"""WebSocket stream for live memory graph updates."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from brain.heartbeat.runtime import Heartbeat, graph_snapshot


router = APIRouter(tags=["memory-stream"])


@router.websocket("/ws/memory")
async def memory_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    runtime = getattr(websocket.app.state, "runtime", None)
    heartbeat: Heartbeat | None = getattr(websocket.app.state, "heartbeat", None)
    graph = getattr(getattr(runtime, "life_runtime", None), "graph", None)

    await websocket.send_json({"type": "snapshot", "data": graph_snapshot(graph)})
    if heartbeat is None:
        return

    try:
        async for delta in heartbeat.subscribe():
            await websocket.send_json({"type": "delta", "data": delta})
    except WebSocketDisconnect:
        return
