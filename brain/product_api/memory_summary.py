"""Memory graph summary helpers for product dashboards."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory

_LIVE_NODE_LIMIT = 220
_LIVE_EDGE_LIMIT = 520
_NODE_TEXT_PREVIEW_LENGTH = 170


def _as_iso(ts: datetime | None) -> str | None:
    return ts.astimezone(UTC).isoformat() if ts else None


def _preview(text: str, max_len: int = _NODE_TEXT_PREVIEW_LENGTH) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def _node_snapshot(node: GraphNode) -> dict[str, object]:
    return {
        "id": node.id,
        "node_type": node.node_type,
        "text": _preview(node.text),
        "confidence": node.confidence,
        "trust": node.trust,
        "phase": node.phase,
        "updated_at_utc": _as_iso(node.updated_at),
        "created_at_utc": _as_iso(node.created_at),
        "source_count": len(node.source_ids),
    }


def _edge_snapshot(edge: GraphEdge) -> dict[str, object]:
    return {
        "id": edge.id,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "edge_type": edge.edge_type,
        "weight": edge.weight,
        "confidence": edge.confidence,
        "created_at_utc": _as_iso(edge.created_at),
    }


def _now_utc() -> str:
    return datetime.now(UTC).isoformat()


def build_memory_summary(graph: InMemoryGraphMemory) -> dict:
    nodes = graph.all_nodes()
    edges = graph.all_edges()
    ordered_nodes = sorted(
        nodes, key=lambda item: (item.updated_at, item.confidence, item.trust), reverse=True
    )
    ordered_edges = sorted(
        edges, key=lambda item: (abs(item.weight), item.confidence), reverse=True
    )

    sampled_nodes = ordered_nodes[:_LIVE_NODE_LIMIT]
    sampled_node_ids = {node.id for node in sampled_nodes}
    sampled_edges = [
        item
        for item in ordered_edges
        if item.source_id in sampled_node_ids and item.target_id in sampled_node_ids
    ]
    if not sampled_edges and sampled_node_ids:
        sampled_edges = [
            item
            for item in ordered_edges
            if item.source_id in sampled_node_ids or item.target_id in sampled_node_ids
        ]

    node_type_counter = Counter(node.node_type for node in nodes)

    belief_ids = [node.id for node in nodes if node.node_type == "belief"]
    return {
        "summary_generated_utc": _now_utc(),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "live_node_count": len(sampled_nodes),
        "live_edge_count": len(sampled_edges[:_LIVE_EDGE_LIMIT]),
        "live_nodes": [_node_snapshot(item) for item in sampled_nodes],
        "live_edges": [_edge_snapshot(item) for item in sampled_edges[:_LIVE_EDGE_LIMIT]],
        "node_type_counts": dict(sorted(node_type_counter.items())),
        "belief_node_count": len(belief_ids),
        "recent_belief_count": len(belief_ids),
        "recent_belief_nodes": tuple(sorted(belief_ids)[:8]),
    }


__all__ = ["build_memory_summary"]
