"""Daemon heartbeat that turns graph memory into a live stream."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory

GraphGetter = Callable[[], InMemoryGraphMemory | None]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _as_iso(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat() if value else None


def _node_state(node: GraphNode) -> str:
    state = node.metadata.get("knowledge_state")
    if isinstance(state, str):
        return state.upper()
    if node.confidence >= 0.72:
        return "KNOW"
    if node.confidence >= 0.38:
        return "UNCERTAIN"
    return "UNKNOWN"


def node_snapshot(node: GraphNode) -> dict[str, Any]:
    updated = node.updated_at or node.created_at
    age_s = max(0.0, (datetime.now(UTC) - updated).total_seconds()) if updated else 0.0
    activation = node.metadata.get("activation", node.confidence + node.trust)
    if not isinstance(activation, (int, float)):
        activation = node.confidence + node.trust
    return {
        "id": node.id,
        "node_type": node.node_type,
        "text": node.text,
        "confidence": node.confidence,
        "trust": node.trust,
        "phase": node.phase,
        "knowledge_state": _node_state(node),
        "activation": float(activation),
        "staleness": age_s / 86_400.0,
        "updated_at_utc": _as_iso(node.updated_at),
        "created_at_utc": _as_iso(node.created_at),
        "source_count": len(node.source_ids),
        "metadata": dict(node.metadata),
    }


def edge_snapshot(edge: GraphEdge) -> dict[str, Any]:
    effective = edge.metadata.get("effective_weight", edge.weight)
    fast = edge.metadata.get("weight_fast", edge.weight)
    slow = edge.metadata.get("weight_slow", edge.weight)
    return {
        "id": edge.id,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "edge_type": edge.edge_type,
        "weight": edge.weight,
        "effective_weight": float(effective)
        if isinstance(effective, (int, float))
        else edge.weight,
        "weight_fast": float(fast) if isinstance(fast, (int, float)) else edge.weight,
        "weight_slow": float(slow) if isinstance(slow, (int, float)) else edge.weight,
        "confidence": edge.confidence,
        "created_at_utc": _as_iso(edge.created_at),
        "metadata": dict(edge.metadata),
    }


def graph_snapshot(graph: InMemoryGraphMemory | None) -> dict[str, Any]:
    nodes = graph.all_nodes() if graph is not None else []
    edges = graph.all_edges() if graph is not None else []
    return {
        "generated_at_utc": _utc_now(),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": [node_snapshot(node) for node in nodes],
        "edges": [edge_snapshot(edge) for edge in edges],
    }


async def snapshot(graph: InMemoryGraphMemory | None) -> dict[str, Any]:
    return graph_snapshot(graph)


class Heartbeat:
    """Runs low-cost graph maintenance and publishes deltas at a fixed cadence."""

    def __init__(
        self,
        *,
        graph_getter: GraphGetter,
        hz: float = 10.0,
        max_queue_size: int = 256,
    ) -> None:
        self._graph_getter = graph_getter
        self._interval = 1.0 / max(float(hz), 0.1)
        self._max_queue_size = max_queue_size
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._sync_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue_size)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = (
            set()
        )
        self._tick_count = 0
        self._last_tick = time.monotonic()

    @property
    def tick_count(self) -> int:
        return self._tick_count

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._last_tick = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="calibra-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def get_nowait(self) -> dict[str, Any]:
        return self._sync_queue.get_nowait()

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        subscriber: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.add((loop, subscriber))
        try:
            while True:
                yield await subscriber.get()
        finally:
            with self._lock:
                self._subscribers.discard((loop, subscriber))

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            now = time.monotonic()
            dt = now - self._last_tick
            self._last_tick = now
            next_tick = self._tick_count + 1
            delta = self._tick(dt, next_tick)
            self._publish(delta)
            self._tick_count = next_tick

    def _tick(self, dt: float, tick_count: int) -> dict[str, Any]:
        graph = self._graph_getter()
        changed_edges: list[GraphEdge] = []
        if graph is not None:
            self._call_optional("brain.homeostasis.memory_metabolism", "tick", dt)
            self._call_optional("brain.homeostasis.contradiction_pressure", "update")
            self._call_optional("brain.homeostasis.trust_decay", "tick", dt)
            changed_edges = self._call_edge_dynamics(graph, dt)

        nodes = graph.all_nodes() if graph is not None else []
        return {
            "type": "tick",
            "tick": tick_count,
            "dt": dt,
            "generated_at_utc": _utc_now(),
            "nodes": [node_snapshot(node) for node in nodes],
            "edges": [edge_snapshot(edge) for edge in changed_edges],
            "removed_node_ids": [],
            "removed_edge_ids": [],
        }

    def _call_optional(self, module_name: str, function_name: str, *args: Any) -> None:
        with contextlib.suppress(Exception):
            module = importlib.import_module(module_name)
            function = getattr(module, function_name, None)
            if callable(function):
                function(*args)

    def _call_edge_dynamics(self, graph: InMemoryGraphMemory, dt: float) -> list[GraphEdge]:
        with contextlib.suppress(Exception):
            module = importlib.import_module("brain.graph_memory.edge_dynamics")
            function = getattr(module, "tick", None)
            if callable(function):
                return list(function(graph, dt))
        return []

    def _publish(self, delta: dict[str, Any]) -> None:
        self._offer_sync(delta)
        with self._lock:
            subscribers = tuple(self._subscribers)
        for loop, subscriber in subscribers:
            loop.call_soon_threadsafe(self._offer_async, subscriber, delta)

    def _offer_sync(self, delta: dict[str, Any]) -> None:
        if self._sync_queue.full():
            with contextlib.suppress(queue.Empty):
                self._sync_queue.get_nowait()
        self._sync_queue.put_nowait(delta)

    def _offer_async(
        self, subscriber: asyncio.Queue[dict[str, Any]], delta: dict[str, Any]
    ) -> None:
        if subscriber.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                subscriber.get_nowait()
        subscriber.put_nowait(delta)


_heartbeat: Heartbeat | None = None


def set_heartbeat(heartbeat: Heartbeat | None) -> None:
    global _heartbeat
    _heartbeat = heartbeat


def get_heartbeat() -> Heartbeat | None:
    return _heartbeat


def start_heartbeat(heartbeat: Heartbeat) -> Heartbeat:
    set_heartbeat(heartbeat)
    heartbeat.start()
    return heartbeat


def stop_heartbeat() -> None:
    heartbeat = get_heartbeat()
    if heartbeat is not None:
        heartbeat.stop()
    set_heartbeat(None)
