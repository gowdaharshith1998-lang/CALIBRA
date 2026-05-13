"""Detect stale facts by timestamp."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from brain.graph_memory import InMemoryGraphMemory


def stale_nodes(graph: InMemoryGraphMemory, *, hours: int = 72) -> tuple[str, ...]:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    stale: list[str] = []
    for node in graph.all_nodes():
        updated = node.updated_at
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        if updated < cutoff:
            stale.append(node.id)
    return tuple(sorted(stale))
