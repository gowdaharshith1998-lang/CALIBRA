"""Traversal entrypoint for scoring graph nodes with query relevance."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from brain.immune import is_quarantined
from brain.research.claim_quality import is_boilerplate, is_too_short
from brain.graph_memory import InMemoryGraphMemory

from .interference import compute_interference
from .amplitude import MemoryAmplitude, score_from_components


@dataclass
class QuantumTraversalResult:
    amplitudes: tuple[MemoryAmplitude, ...]


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


def _freshness(node, *, now: datetime | None = None) -> float:
    return 1.0


def _evidence_strength(node) -> float:
    return 1.0 if getattr(node, "source_ids", ()) else 0.2


def _centrality(graph: InMemoryGraphMemory, node_id: str) -> float:
    degree = len(graph.outgoing_edges(node_id)) + len(graph.incoming_edges(node_id))
    total = max(1, len(graph.all_nodes()))
    return degree / total


def traverse_memory(graph: InMemoryGraphMemory, query: str) -> tuple[MemoryAmplitude, ...]:
    q = _normalize(query)
    query_tokens = tuple(tok for tok in q.split() if tok)
    nodes = [node for node in graph.all_nodes() if not is_quarantined(node)]

    duplicates = Counter(_normalize(node.text) for node in nodes if node.node_type == "belief")
    duplicate_penalty = {text: max(0.0, (count - 1) * 0.05) for text, count in duplicates.items()}

    profile_map = {item.node_id: item for item in compute_interference(graph, tuple(node.id for node in nodes))}
    amplitudes: list[MemoryAmplitude] = []

    for node in nodes:
        if node.node_type != "belief":
            continue

        node_text = _normalize(node.text)
        token_overlap = len(set(query_tokens).intersection(set(node_text.split())))
        relevance = (token_overlap / max(1, len(query_tokens))) if query_tokens else 0.05

        trust = float(getattr(node, "trust", 0.5))
        freshness = _freshness(node)
        centrality = _centrality(graph, node.id)
        evidence_strength = _evidence_strength(node)

        profile = profile_map.get(node.id)
        agreement = profile.agreement_boost if profile else 0.0
        contradiction = profile.contradiction_penalty if profile else 0.0

        weak_penalty = 0.0
        if is_too_short(node.text) or is_boilerplate(node.text):
            weak_penalty += 0.35
        if trust < 0.45:
            weak_penalty += 0.25

        penalties = {
            "contradiction_penalty": contradiction,
            "weak_claim_penalty": weak_penalty,
            "duplicate_penalty": duplicate_penalty.get(node_text, 0.0),
        }

        score = score_from_components(
            relevance=relevance,
            trust=trust,
            evidence_strength=evidence_strength,
            freshness=freshness,
            centrality=centrality,
            agreement_boost=agreement,
            penalties=penalties,
        )

        amplitudes.append(
            MemoryAmplitude(
                node_id=node.id,
                score=score,
                relevance=relevance,
                trust=trust,
                evidence_strength=evidence_strength,
                freshness=freshness,
                centrality=centrality,
                agreement_boost=agreement,
                penalties=penalties,
                snippet=node.text,
            )
        )

    return tuple(sorted(amplitudes, key=lambda item: (item.score, item.snippet), reverse=True))
