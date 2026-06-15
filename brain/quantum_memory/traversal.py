"""Traversal and graph-based candidate scoring for quantum-memory retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from brain.graph_memory import InMemoryGraphMemory
from brain.immune import is_quarantined
from brain.research.claim_quality import is_boilerplate, is_too_short

from .amplitude import (
    MemoryAmplitude,
    born_rule_probability,
    compute_amplitude,
    score_from_components,
)
from .interference import compute_interference


@dataclass
class QuantumTraversalResult:
    amplitudes: tuple[MemoryAmplitude, ...]


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


def _freshness(node) -> float:
    # Preserve legacy intent and provide a stable recency-like signal.
    return float(getattr(node, "freshness", 0.0) or 0.0)


def _evidence_strength(node) -> float:
    return 1.0 if getattr(node, "source_ids", ()) else 0.2


def _centrality(graph: InMemoryGraphMemory, node_id: str) -> float:
    nodes = len(tuple(graph.all_nodes()))
    if nodes <= 1:
        return 0.0
    degree = len(graph.outgoing_edges(node_id)) + len(graph.incoming_edges(node_id))
    return min(1.0, degree / max(1, nodes))


def traverse_memory(graph: InMemoryGraphMemory, query: str) -> tuple[MemoryAmplitude, ...]:
    """Return candidate amplitudes for compatibility with legacy tests."""
    q = _normalize(query)
    query_tokens = tuple(tok for tok in q.split() if tok)

    nodes = tuple(node for node in graph.all_nodes() if not is_quarantined(node))
    duplicates = Counter(_normalize(node.text) for node in nodes if node.node_type == "belief")
    duplicate_penalty = {text: max(0.0, (count - 1) * 0.05) for text, count in duplicates.items()}

    profile_map = {
        item.node_id: item for item in compute_interference(graph, tuple(node.id for node in nodes))
    }
    amplitudes: list[MemoryAmplitude] = []

    for node in nodes:
        if node.node_type != "belief":
            continue

        node_text = _normalize(node.text)
        if not node_text:
            continue

        overlap = len(set(query_tokens).intersection(set(node_text.split())))
        relevance = overlap / max(1, len(query_tokens)) if query_tokens else 0.0
        trust = float(getattr(node, "trust", 0.5))
        freshness = _freshness(node)
        centrality = _centrality(graph, node.id)
        evidence_strength = _evidence_strength(node)

        profile = profile_map.get(node.id)
        agreement = float(getattr(profile, "agreement_boost", 0.0)) if profile is not None else 0.0
        contradiction = (
            float(getattr(profile, "contradiction_penalty", 0.0)) if profile is not None else 0.0
        )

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
        # Tie complex phase to recency and keep text-level score as magnitude.
        amp = compute_amplitude(score, trust, freshness)
        if np.isclose(abs(amp), 0.0):
            amp = 0.0 + 0.0j
        amplitude_prob = float(born_rule_probability(amp))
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
                amplitude=amp,
            )
        )
        # Preserve side-effect-free compatibility field used by potential callers.
        assert amplitude_prob >= 0.0

    return tuple(sorted(amplitudes, key=lambda item: (item.score, item.snippet), reverse=True))


def quantum_walk(
    graph_adjacency: np.ndarray, n_steps: int = 5, *, start_index: int = 0
) -> np.ndarray:
    """Continuous-time quantum walk from a basis-state initial condition."""
    adjacency = np.asarray(graph_adjacency, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("graph_adjacency must be a square matrix")
    if adjacency.shape[0] == 0:
        raise ValueError("graph_adjacency must be at least 1x1")
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative")

    n = adjacency.shape[0]
    if not 0 <= start_index < n:
        raise ValueError("start_index must be a valid node index")
    if n == 1:
        return np.array([1.0 + 0j])

    psi0 = np.zeros(n, dtype=np.complex128)
    psi0[start_index] = 1.0
    if n_steps == 0:
        return psi0

    try:
        from scipy.linalg import expm

        U = expm(-1j * adjacency * float(n_steps))
    except Exception:
        values, vectors = np.linalg.eig(adjacency.astype(np.complex128))
        inv = np.linalg.inv(vectors)
        U = vectors @ np.diag(np.exp(-1j * values * float(n_steps))) @ inv

    return U @ psi0


def build_ring_adjacency(n_nodes: int) -> np.ndarray:
    """Small helper used by tests; returns nearest-neighbor cycle adjacency."""
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    adj = np.zeros((n_nodes, n_nodes), dtype=float)
    for idx in range(n_nodes):
        adj[idx, (idx - 1) % n_nodes] = 1.0
        adj[idx, (idx + 1) % n_nodes] = 1.0
    return adj


__all__ = [
    "QuantumTraversalResult",
    "traverse_memory",
    "quantum_walk",
    "build_ring_adjacency",
]
