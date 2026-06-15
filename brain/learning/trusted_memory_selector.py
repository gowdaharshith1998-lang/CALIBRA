"""Select evidence-backed, trusted memory nodes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from brain.graph_memory import InMemoryGraphMemory
from brain.immune import is_quarantined
from brain.memory_quality import weak_node_ids
from brain.research.claim_quality import is_boilerplate, is_too_short


@dataclass(frozen=True)
class TrustedTrainingExample:
    id: str
    instruction: str
    input: str
    output: str
    facts: tuple[str, ...]
    evidence_node_ids: tuple[str, ...]
    source_node_ids: tuple[str, ...]
    tags: tuple[str, ...]
    created_at: datetime


class TrustedMemorySelector:
    def __init__(
        self,
        *,
        trust_threshold: float = 0.65,
        duplicate_check: bool = True,
        allowed_source_types: tuple[str, ...] | None = (
            "manual_text",
            "web_page",
            "uploaded_file",
            "manual_note",
        ),
    ) -> None:
        self.trust_threshold = trust_threshold
        self.duplicate_check = duplicate_check
        self.allowed_source_types = tuple(allowed_source_types or ())

    def _has_evidence(self, graph: InMemoryGraphMemory, node) -> bool:
        outgoing = graph.outgoing_edges(node.id, edge_types={"derived_from"})
        incoming = graph.incoming_edges(node.id, edge_types={"derived_from"})
        return bool(outgoing or incoming)

    def _has_allowed_source(self, graph: InMemoryGraphMemory, node) -> bool:
        if not self.allowed_source_types:
            return True
        for source_id in getattr(node, "source_ids", ()):
            source_node = graph.get_node(source_id)
            if source_node is None:
                continue
            source_type = getattr(source_node, "metadata", {}).get("source_type")
            if source_type in self.allowed_source_types:
                return True
        # Fallback: if no explicit source metadata, consider manually created nodes trusted enough.
        return not bool(getattr(node, "source_ids", ()))

    def _has_contradiction(self, graph: InMemoryGraphMemory, node_id: str) -> bool:
        edges = graph.outgoing_edges(node_id) + graph.incoming_edges(node_id)
        return any(edge.edge_type == "contradicts" for edge in edges)

    def is_trusted(self, node, graph: InMemoryGraphMemory | None = None) -> bool:
        if node.node_type != "belief":
            return False
        if getattr(node, "trust", 0.0) < self.trust_threshold:
            return False
        if node.id in weak_node_ids(graph) if graph is not None else False:
            return False
        if is_quarantined(node):
            return False
        if graph is not None and self._has_contradiction(graph, node.id):
            return False
        if graph is not None and not self._has_evidence(graph, node):
            return False
        if self.duplicate_check and graph is not None:
            duplicates = [
                other.id
                for other in graph.all_nodes()
                if other.node_type == "belief" and other.text == node.text
            ]
            if len(duplicates) > 1 and node.id != sorted(duplicates)[0]:
                return False
        if graph is not None and not self._has_allowed_source(graph, node):
            return False
        if is_too_short(node.text) or is_boilerplate(node.text):
            return False
        return True

    def select(self, graph: InMemoryGraphMemory) -> tuple[str, ...]:
        selected = []
        for node in graph.all_nodes():
            if self.is_trusted(node, graph):
                selected.append(node.id)
        return tuple(sorted(selected))
