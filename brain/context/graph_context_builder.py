"""Compile graph traversal outputs into compact context packets."""

from __future__ import annotations

from datetime import UTC, datetime

from brain.graph_memory import GraphTraversal, InMemoryGraphMemory
from brain.reality.freshness import is_expired

from .context_packet import ContextFact, ContextPacket


class GraphContextBuilder:
    def __init__(
        self,
        graph: InMemoryGraphMemory,
        traversal: GraphTraversal | None = None,
    ) -> None:
        self.graph = graph
        self.traversal = traversal or GraphTraversal(graph)

    def build(self, query: str, *, limit: int = 8) -> ContextPacket:
        traversal_result = self.traversal.traverse(
            query,
            limit=limit,
            edge_types={"supports", "derived_from", "similar_to", "used_by_skill"},
        )

        facts: list[ContextFact] = []
        warnings: list[str] = []

        for node_id in traversal_result.ranked_node_ids:
            node = self.graph.get_node(node_id)
            if node is None:
                continue
            facts.append(
                ContextFact(
                    node_id=node.id,
                    text=node.text,
                    confidence=node.confidence,
                    trust=node.trust,
                    freshness=node.freshness,
                    source_ids=node.source_ids,
                )
            )

            if node.freshness is not None and is_expired(
                node.updated_at, node.freshness, now=datetime.now(UTC)
            ):
                warnings.append(f"node {node.id} may be stale")

            if node.trust < 0.6:
                warnings.append(f"node {node.id} has low trust ({node.trust:.2f})")

            for edge in self.graph.outgoing_edges(node_id):
                if edge.edge_type in {"contradicts", "alternative_to"}:
                    warnings.append(f"node {node.id} has contradiction edge {edge.edge_type}")

            for edge in self.graph.incoming_edges(node_id):
                if edge.edge_type in {"contradicts", "alternative_to"}:
                    warnings.append(f"node {node.id} has contradiction edge {edge.edge_type}")

        return ContextPacket(
            query=query,
            facts=tuple(facts),
            warnings=tuple(dict.fromkeys(warnings)),
            rationale=traversal_result.rationale,
        )
