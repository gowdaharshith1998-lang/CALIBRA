"""Collapse helpers for quantum-memory states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .state import MemoryState


@dataclass(frozen=True)
class CollapsedContext:
    """Compatibility return type for legacy retrieval tests."""

    query: str
    selected_node_ids: tuple[str, ...]
    facts: tuple[str, ...]
    amplitudes: tuple[LegacyAmplitude, ...]
    rationale: str


@dataclass(frozen=True)
class LegacyAmplitude:
    node_id: str
    score: float
    snippet: str = ""
    amplitude: complex = 0j


def collapse(state: MemoryState, observable: np.ndarray) -> tuple[float, MemoryState]:
    """Project ``state`` onto eigenprojectors of ``observable`` and sample outcome.

    The returned tuple is ``(eigenvalue, post_state)`` where ``post_state`` is
    the normalized projection of the input state onto the sampled eigenspace.
    """
    if state.amplitudes.size == 0:
        raise ValueError("Cannot collapse an empty state")

    obs = np.asarray(observable, dtype=np.complex128)
    if obs.shape != (state.amplitudes.size, state.amplitudes.size):
        raise ValueError("observable dimensions must match state dimension")
    if not np.isfinite(obs).all():
        raise ValueError("observable must contain finite values")

    values, vectors = np.linalg.eigh(obs)
    if values.size == 0:
        raise ValueError("observable must have at least one eigenvalue")

    probs: list[float] = []
    projected: list[np.ndarray] = []
    for idx, _value in enumerate(values):
        vec = vectors[:, idx]
        projector = np.outer(vec, vec.conj())
        post = projector @ state.amplitudes
        p = float(np.real(np.vdot(state.amplitudes, post)))
        if p < 0.0:
            p = 0.0
        probs.append(p)
        projected.append(post)

    probs_arr = np.asarray(probs, dtype=float)
    if probs_arr.sum() <= 0:
        idx = int(np.argmax(probs_arr))
    else:
        idx = int(np.random.choice(len(probs), p=probs_arr / probs_arr.sum()))

    post_state = projected[idx]
    norm = np.linalg.norm(post_state)
    if norm <= 0.0:
        # Degenerate case (e.g., malformed observable): fallback to closest basis.
        support = int(np.argmax(np.abs(state.amplitudes)))
        post_state = np.zeros_like(state.amplitudes)
        post_state[support] = 1.0 + 0.0j
        norm = 1.0

    normalized = post_state / norm
    eigenvalue = values[idx]
    return float(np.real_if_close(eigenvalue, tol=1e-12)), MemoryState(
        normalized, state.basis_labels
    )


def collapse_nodes(
    query: str,
    candidates: tuple,
    *,
    limit: int = 8,
) -> CollapsedContext:
    """Backward-compatible deterministic collapse wrapper for legacy tests."""
    ordered = tuple(sorted(candidates, key=lambda item: getattr(item, "score", 0.0), reverse=True))
    selected = ordered[:limit]

    facts: list[str] = []
    node_ids: list[str] = []
    for item in selected:
        node_id = str(getattr(item, "node_id", ""))
        snippet = str(getattr(item, "snippet", ""))
        if snippet and snippet not in facts:
            facts.append(snippet)
        if node_id and node_id not in node_ids:
            node_ids.append(node_id)

    rationale = "score-ranked collapse"
    if not selected:
        rationale = "no candidates"
    else:
        rationale = f"{rationale}; top_score={getattr(selected[0], 'score', 0.0):.4f}"

    return CollapsedContext(
        query=query,
        selected_node_ids=tuple(node_ids),
        facts=tuple(facts[:limit]),
        amplitudes=tuple(
            LegacyAmplitude(
                node_id=str(getattr(item, "node_id", "")),
                score=float(getattr(item, "score", 0.0)),
                snippet=str(getattr(item, "snippet", "")),
                amplitude=getattr(item, "amplitude", 0j),
            )
            for item in selected
        ),
        rationale=rationale,
    )


__all__ = ["CollapsedContext", "collapse", "collapse_nodes", "LegacyAmplitude"]
