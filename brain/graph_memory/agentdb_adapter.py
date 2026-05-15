"""Stub adapter for AgentDB integration. Real implementation deferred to v0.3.1.

See ``docs/AGENTDB_INTEGRATION_DESIGN.md`` for the design pass that informs
v0.3.1. The point of this shell is to lock the surface of the adapter so the
rest of the codebase can be wired to it incrementally, without taking on the
AgentDB dependency until v0.3.1 ships.
"""

from __future__ import annotations


class AgentDBAdapter:
    """Placeholder. ``is_available`` returns ``False`` and all real
    methods raise ``NotImplementedError``.

    The intended v0.3.1 surface is a secondary embedding index sitting next to
    ``brain/graph_memory/graph.py``. The SQLite-backed graph stays
    authoritative for structure; AgentDB augments retrieval for semantic
    similarity over belief text.
    """

    def __init__(self) -> None:
        self._available = False

    def is_available(self) -> bool:
        return self._available

    def index_belief(self, belief_id: str, text: str, embedding: list[float]) -> None:
        raise NotImplementedError("AgentDB integration deferred to v0.3.1")

    def search_similar(self, query_embedding: list[float], top_k: int = 10) -> list[dict]:
        raise NotImplementedError("AgentDB integration deferred to v0.3.1")


__all__ = ["AgentDBAdapter"]
