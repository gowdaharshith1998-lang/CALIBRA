"""Tests for the memory heartbeat runtime."""

from __future__ import annotations

import asyncio
import time

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.heartbeat.runtime import Heartbeat


def _graph() -> InMemoryGraphMemory:
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(id="n1", node_type="belief", text="Calibra has live memory", confidence=0.8)
    )
    graph.add_node(
        GraphNode(id="n2", node_type="evidence", text="WebSocket stream test", confidence=0.7)
    )
    graph.add_edge(
        GraphEdge(id="e1", source_id="n2", target_id="n1", edge_type="supports", weight=1.0)
    )
    return graph


def test_heartbeat_starts_publishes_and_stops() -> None:
    heartbeat = Heartbeat(graph_getter=_graph, hz=20.0)

    heartbeat.start()
    try:
        deadline = time.time() + 1.0
        while time.time() < deadline and heartbeat.tick_count == 0:
            time.sleep(0.02)

        assert heartbeat.tick_count > 0
        delta = heartbeat.get_nowait()
        assert delta["tick"] >= 1
        assert "nodes" in delta
        assert "edges" in delta
    finally:
        heartbeat.stop()

    assert not heartbeat.is_running


def test_heartbeat_subscribe_receives_deltas() -> None:
    async def run() -> None:
        heartbeat = Heartbeat(graph_getter=_graph, hz=20.0)
        heartbeat.start()
        try:
            stream = heartbeat.subscribe()
            delta = await asyncio.wait_for(anext(stream), timeout=1.0)
            assert delta["type"] == "tick"
            assert delta["edges"][0]["id"] == "e1"
        finally:
            heartbeat.stop()

    asyncio.run(run())
