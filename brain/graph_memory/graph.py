"""Dependency-free in-memory graph memory implementation."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone

from .edge import GraphEdge
from .node import GraphNode


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class InMemoryGraphMemory:
    """Graph container with nodes and directed edges."""

    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._out_edges: dict[str, list[str]] = defaultdict(list)
        self._in_edges: dict[str, list[str]] = defaultdict(list)

    def add_node(self, node: GraphNode) -> GraphNode:
        node.updated_at = node.updated_at or datetime.now(timezone.utc)
        self._nodes[node.id] = node
        return node

    def add_edge(self, edge: GraphEdge) -> GraphEdge:
        self._edges[edge.id] = edge
        self._out_edges[edge.source_id].append(edge.id)
        self._in_edges[edge.target_id].append(edge.id)
        return edge

    def get_node(self, node_id: str) -> GraphNode | None:
        return self._nodes.get(node_id)

    def _filter_edges(self, edges: list[str], edge_types: set[str] | None) -> list[GraphEdge]:
        if edge_types is None:
            return [self._edges[eid] for eid in edges if eid in self._edges]
        return [
            self._edges[eid]
            for eid in edges
            if eid in self._edges and self._edges[eid].edge_type in edge_types
        ]

    def outgoing_edges(self, node_id: str, edge_types: set[str] | None = None) -> list[GraphEdge]:
        return self._filter_edges(self._out_edges.get(node_id, []), edge_types)

    def incoming_edges(self, node_id: str, edge_types: set[str] | None = None) -> list[GraphEdge]:
        return self._filter_edges(self._in_edges.get(node_id, []), edge_types)

    def neighbors(self, node_id: str, edge_types: set[str] | None = None) -> list[GraphNode]:
        seen = []
        unique = set()

        for edge in self.outgoing_edges(node_id, edge_types=edge_types):
            nid = edge.target_id
            if nid not in unique:
                unique.add(nid)
                node = self.get_node(nid)
                if node is not None:
                    seen.append(node)

        for edge in self.incoming_edges(node_id, edge_types=edge_types):
            nid = edge.source_id
            if nid not in unique:
                unique.add(nid)
                node = self.get_node(nid)
                if node is not None:
                    seen.append(node)

        return seen

    def find_by_text(
        self,
        query: str,
        *,
        limit: int = 10,
        allow_zero_overlap: bool = False,
    ) -> list[GraphNode]:
        query_tokens = set(_tokenize(query))
        scored: list[tuple[float, GraphNode]] = []
        for node in self._nodes.values():
            tokens = _tokenize(node.text)
            token_hits = len(query_tokens.intersection(tokens))
            if query_tokens and not allow_zero_overlap and token_hits == 0:
                continue
            if not query_tokens:
                lexical = 0.0
            else:
                lexical = float(token_hits) / max(1, len(query_tokens))
            score = lexical + (0.1 * node.confidence) + (0.1 * node.trust)
            if score > 0:
                scored.append((score, node))

        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at.timestamp()), reverse=True)
        return [node for _, node in scored[:limit]]

    def all_nodes(self) -> list[GraphNode]:
        return list(self._nodes.values())

    def all_edges(self) -> list[GraphEdge]:
        return list(self._edges.values())
