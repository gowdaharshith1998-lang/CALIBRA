"""Traversal over in-memory graph memory."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .graph import InMemoryGraphMemory, _tokenize
from .node import GraphNode


@dataclass
class TraversalResult:
    query: str
    visited_node_ids: tuple[str, ...]
    ranked_node_ids: tuple[str, ...]
    rationale: str
    score_by_node: dict[str, float]


class GraphTraversal:
    def __init__(self, graph: InMemoryGraphMemory) -> None:
        self.graph = graph

    def _node_score(self, node: GraphNode, query: str) -> float:
        query_tokens = set(_tokenize(query))
        node_tokens = set(_tokenize(node.text))
        if not query_tokens:
            lexical = 0.0
        else:
            lexical = len(query_tokens.intersection(node_tokens)) / len(query_tokens)
        return lexical * 1.5 + 0.5 * node.confidence + 0.5 * node.trust

    def _start_nodes(self, query: str, limit: int) -> list[str]:
        nodes = self.graph.find_by_text(query, limit=limit)
        return [node.id for node in nodes]

    def traverse(
        self,
        query: str,
        *,
        start_node_ids: list[str] | None = None,
        max_depth: int = 2,
        limit: int = 10,
        edge_types: set[str] | None = None,
    ) -> TraversalResult:
        epsilon = 1e-9
        start_ids = (
            list(start_node_ids)
            if start_node_ids is not None
            else self._start_nodes(query, limit=limit)
        )

        if not start_ids:
            return TraversalResult(
                query=query,
                visited_node_ids=(),
                ranked_node_ids=(),
                rationale="no graph entries matched query",
                score_by_node={},
            )

        scores: dict[str, float] = {}
        q: deque[tuple[str, int, float]] = deque()
        for node_id in start_ids:
            node = self.graph.get_node(node_id)
            if node is None:
                continue
            score = self._node_score(node, query)
            normalized_score = max(score, 0.0)
            scores[node_id] = normalized_score
            q.append((node_id, 0, normalized_score))

        if not scores:
            return TraversalResult(
                query=query,
                visited_node_ids=(),
                ranked_node_ids=(),
                rationale="start nodes were not present in graph",
                score_by_node={},
            )

        while q:
            node_id, depth, enqueued_score = q.popleft()
            current_score = scores.get(node_id, 0.0)
            if current_score < enqueued_score - epsilon:
                continue
            if current_score < 0:
                continue
            if depth >= max_depth:
                continue

            node = self.graph.get_node(node_id)
            if node is None:
                continue

            for edge in self.graph.outgoing_edges(node_id, edge_types=edge_types):
                target = self.graph.get_node(edge.target_id)
                if target is None:
                    continue

                next_depth = depth + 1
                if next_depth > max_depth:
                    continue

                parent_bonus = current_score * float(edge.weight)
                candidate = parent_bonus + (0.001 * next_depth)
                old = scores.get(target.id, float("-inf"))

                if candidate > old + epsilon and (
                    next_depth < max_depth or target.id not in scores
                ):
                    scores[target.id] = candidate
                    q.append((target.id, next_depth, candidate))

            for edge in self.graph.incoming_edges(node_id, edge_types=edge_types):
                source = self.graph.get_node(edge.source_id)
                if source is None:
                    continue

                next_depth = depth + 1
                if next_depth > max_depth:
                    continue

                parent_bonus = current_score * float(edge.weight)
                candidate = parent_bonus + (0.001 * next_depth)
                old = scores.get(source.id, float("-inf"))

                if candidate > old + epsilon and (
                    next_depth < max_depth or source.id not in scores
                ):
                    scores[source.id] = candidate
                    q.append((source.id, next_depth, candidate))
        ranked = sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True)
        ranked_ids = [node_id for node_id, _ in ranked[:limit]]
        rationale = (
            f"traversed from {len(start_ids)} start node(s) to depth {max_depth}; "
            f"visited {len(scores)} unique nodes"
        )
        return TraversalResult(
            query=query,
            visited_node_ids=tuple(scores),
            ranked_node_ids=tuple(ranked_ids),
            rationale=rationale,
            score_by_node=dict(scores),
        )
