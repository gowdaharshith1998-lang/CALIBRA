"""Deletion query helpers for graph memories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from brain.graph_memory import InMemoryGraphMemory


@dataclass
class DeleteRequest:
    id: str
    query: str
    created_at: datetime
    reason: str = ""


def find_nodes_for_delete(graph: InMemoryGraphMemory, query: str) -> list[str]:
    target = query.strip().lower()
    if not target:
        return []
    return [node.id for node in graph.all_nodes() if target in node.text.lower()]


def mark_nodes_deleted(graph: InMemoryGraphMemory, node_ids: list[str], reason: str = "") -> list[str]:
    now = datetime.now(timezone.utc).isoformat()
    changed: list[str] = []
    for node_id in node_ids:
        node = graph.get_node(node_id)
        if node is None:
            continue
        metadata = dict(node.metadata)
        metadata["deleted"] = True
        metadata["deleted_at"] = now
        if reason:
            metadata["delete_reason"] = reason
        node.metadata = metadata
        changed.append(node_id)
    return changed
