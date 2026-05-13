"""Select best quantum context for query answering."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory

from .collapse import collapse_nodes
from .traversal import traverse_memory


def select_collapsed_context(graph: InMemoryGraphMemory, query: str, *, limit: int = 8):
    amplitudes = traverse_memory(graph, query)
    return collapse_nodes(query, amplitudes, limit=limit)
