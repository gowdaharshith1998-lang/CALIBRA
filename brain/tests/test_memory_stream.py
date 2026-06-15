"""WebSocket tests for the live memory stream."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from brain.graph_memory import GraphEdge, GraphNode
from brain.heartbeat.runtime import Heartbeat
from brain.local_api.server import build_app
from brain.local_api.state import LocalApiRuntime


def test_memory_websocket_sends_snapshot_and_delta(tmp_path: Path) -> None:
    runtime = LocalApiRuntime.build(root=tmp_path / "runtime", model_cache_path=tmp_path / "cache")
    graph = runtime.life_runtime.graph
    graph.add_node(
        GraphNode(id="n1", node_type="belief", text="Calibra streams memory", confidence=0.9)
    )
    graph.add_node(
        GraphNode(id="n2", node_type="evidence", text="A WebSocket delta exists", confidence=0.8)
    )
    graph.add_edge(
        GraphEdge(id="e1", source_id="n2", target_id="n1", edge_type="supports", weight=1.0)
    )
    heartbeat = Heartbeat(graph_getter=lambda: graph, hz=20.0)

    app = build_app(runtime=runtime, heartbeat=heartbeat, local_only=False)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/memory") as websocket:
            snapshot = websocket.receive_json()
            assert snapshot["type"] == "snapshot"
            assert snapshot["data"]["nodes"][0]["id"] in {"n1", "n2"}

            heartbeat.start()
            delta = websocket.receive_json()
            assert delta["type"] == "delta"
            assert delta["data"]["type"] == "tick"

    heartbeat.stop()
