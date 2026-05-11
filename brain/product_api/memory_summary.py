"""Memory graph summary helpers for product dashboards."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from brain.graph_memory import InMemoryGraphMemory


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_memory_summary(graph: InMemoryGraphMemory) -> dict:
    nodes = graph.all_nodes()
    edges = graph.all_edges()
    node_type_counter = Counter(node.node_type for node in nodes)

    belief_ids = [node.id for node in nodes if node.node_type == "belief"]
    return {
        "summary_generated_utc": _now_utc(),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "node_type_counts": dict(sorted(node_type_counter.items())),
        "belief_node_count": len(belief_ids),
        "recent_belief_count": len(belief_ids),
        "recent_belief_nodes": tuple(sorted(belief_ids)[:8]),
    }


__all__ = ["build_memory_summary"]
