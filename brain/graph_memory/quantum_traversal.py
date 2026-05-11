"""Quantum-inspired traversal scoring extension."""

from __future__ import annotations

import cmath
from dataclasses import dataclass
from math import cos

from .traversal import GraphTraversal, TraversalResult


@dataclass
class QuantumTraversalResult(TraversalResult):
    interference_by_node: dict[str, str] = None
    amplitude_by_node: dict[str, complex] = None

    def __post_init__(self) -> None:
        if self.interference_by_node is None:
            self.interference_by_node = {}
        if self.amplitude_by_node is None:
            self.amplitude_by_node = {}


class QuantumGraphTraversal(GraphTraversal):
    """Traversal that adjusts scores using node amplitudes + edge phase effects."""

    def _edge_interference(self, edge_type: str) -> str:
        if edge_type == "contradicts" or edge_type == "alternative_to":
            return "destructive"
        if edge_type in {"supports", "derived_from", "used_by_skill", "similar_to"}:
            return "constructive"
        return "neutral"

    def _coherence_delta(
        self,
        edge_mode: str,
        current_score: float,
        source_amp: complex,
        target_amp: complex,
        edge_weight: float,
    ) -> tuple[str, float]:
        try:
            phase_alignment = cos(cmath.phase(target_amp) - cmath.phase(source_amp))
            amp_strength = abs(source_amp) * abs(target_amp)
        except (TypeError, ValueError):
            phase_alignment = 1.0
            amp_strength = 1.0

        if edge_mode == "constructive":
            delta = current_score * edge_weight * (1.0 + 0.25 * phase_alignment) * amp_strength
        elif edge_mode == "destructive":
            delta = -current_score * edge_weight * (1.0 + 0.25 * phase_alignment) * amp_strength
        else:
            delta = current_score * edge_weight * 0.1 * amp_strength
        return edge_mode, float(delta)

    def traverse(
        self,
        query: str,
        *,
        start_node_ids: list[str] | None = None,
        max_depth: int = 2,
        limit: int = 10,
        edge_types: set[str] | None = None,
    ) -> QuantumTraversalResult:
        base = super().traverse(
            query,
            start_node_ids=start_node_ids,
            max_depth=max_depth,
            limit=limit,
            edge_types=edge_types,
        )

        interference_by_node: dict[str, str] = {}
        amplitude_by_node: dict[str, complex] = {}
        processed_edge_ids: set[str] = set()

        ranked_nodes = [self.graph.get_node(node_id) for node_id in base.ranked_node_ids]
        ranked_nodes = [node for node in ranked_nodes if node is not None]
        for node in ranked_nodes:
            amplitude_by_node[node.id] = node.amplitude

        adjusted = dict(base.score_by_node)
        # Re-score with edge-aware coherence penalties/boosts, and include incoming
        # edges to align with traversal behavior.
        for node_id, current_score in list(base.score_by_node.items()):
            node = self.graph.get_node(node_id)
            if node is None:
                continue

            for edge in self.graph.outgoing_edges(node_id):
                if edge.id in processed_edge_ids:
                    continue
                target = self.graph.get_node(edge.target_id)
                if target is None:
                    continue
                processed_edge_ids.add(edge.id)
                edge_mode, delta = self._coherence_delta(
                    self._edge_interference(edge.edge_type),
                    current_score,
                    node.amplitude,
                    target.amplitude,
                    float(edge.weight),
                )
                adjusted[target.id] = adjusted.get(target.id, 0.0) + delta
                if edge_mode != "neutral":
                    interference_by_node[target.id] = edge_mode

            for edge in self.graph.incoming_edges(node_id):
                if edge.id in processed_edge_ids:
                    continue
                source = self.graph.get_node(edge.source_id)
                if source is None:
                    continue
                processed_edge_ids.add(edge.id)
                edge_mode, delta = self._coherence_delta(
                    self._edge_interference(edge.edge_type),
                    current_score,
                    node.amplitude,
                    source.amplitude,
                    float(edge.weight),
                )
                adjusted[source.id] = adjusted.get(source.id, 0.0) + delta
                if edge_mode != "neutral":
                    interference_by_node[source.id] = edge_mode

        # Include base ranking nodes in amplitude map so serializers and callers can
        # always resolve at least those values.
        for node_id in base.score_by_node:
            if node_id not in amplitude_by_node:
                node = self.graph.get_node(node_id)
                if node is not None:
                    amplitude_by_node[node_id] = node.amplitude

        ranked = sorted(adjusted.items(), key=lambda item: (item[1], item[0]), reverse=True)
        ranked_ids = [node_id for node_id, _ in ranked[:limit]]
        if not interference_by_node:
            for node_id in ranked_ids:
                interference_by_node.setdefault(node_id, "neutral")

        return QuantumTraversalResult(
            query=base.query,
            visited_node_ids=base.visited_node_ids,
            ranked_node_ids=tuple(ranked_ids),
            rationale=base.rationale + " [quantum-adjusted]",
            score_by_node=adjusted,
            interference_by_node=interference_by_node,
            amplitude_by_node=amplitude_by_node,
        )
