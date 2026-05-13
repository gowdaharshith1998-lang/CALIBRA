"""Graph memory package."""

from .edge import EdgeType, GraphEdge
from .node import GraphNode, NodeType
from .graph import InMemoryGraphMemory
from .traversal import GraphTraversal, TraversalResult
from .quantum_traversal import QuantumGraphTraversal, QuantumTraversalResult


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
