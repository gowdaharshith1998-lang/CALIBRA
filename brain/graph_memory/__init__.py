"""Graph memory package."""

from .edge import EdgeType, GraphEdge
from .graph import InMemoryGraphMemory
from .node import GraphNode, NodeType
from .quantum_traversal import QuantumGraphTraversal, QuantumTraversalResult
from .traversal import GraphTraversal, TraversalResult


async def snapshot(graph: InMemoryGraphMemory) -> dict:
    from brain.heartbeat.runtime import snapshot as _snapshot

    return await _snapshot(graph)


__all__ = [
    "EdgeType",
    "GraphEdge",
    "GraphNode",
    "NodeType",
    "InMemoryGraphMemory",
    "GraphTraversal",
    "TraversalResult",
    "QuantumGraphTraversal",
    "QuantumTraversalResult",
    "snapshot",
]
