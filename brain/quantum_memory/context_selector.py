"""Context-selection helpers for quantum-memory states."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .collapse import collapse, collapse_nodes
from .state import MemoryState
from .traversal import traverse_memory


def select_collapsed_context(memories, query_observable, *, limit: int = 8):
    """Select evidence context from memory candidates.

    New signature:
    ``select_collapsed_context(memories, query_observable)`` where ``memories`` is
    an iterable of objects with ``node_id`` and ``amplitude`` and ``query_observable``
    is an Hermitian operator.

    Backward-compatible legacy signature:
    ``select_collapsed_context(graph, query, limit=8)`` returns the same legacy
    ``CollapsedContext`` as ``collapse_nodes``.
    """
    # Legacy signature: (graph, query)
    from brain.graph_memory import InMemoryGraphMemory

    if isinstance(memories, InMemoryGraphMemory) and isinstance(query_observable, str):
        amplitudes = traverse_memory(memories, query_observable)
        return collapse_nodes(query_observable, amplitudes, limit=limit)

    if not isinstance(query_observable, np.ndarray):
        query_observable = np.asarray(query_observable, dtype=np.complex128)
    if query_observable.ndim != 2 or query_observable.shape[0] != query_observable.shape[1]:
        raise ValueError("query_observable must be a square matrix")

    amplitudes: list[complex] = []
    basis_labels: list[str] = []
    if not isinstance(memories, Iterable):
        raise TypeError("memories must be an iterable in the new API")

    for mem in memories:
        amp = getattr(mem, "amplitude", None)
        if amp is None:
            score = float(getattr(mem, "score", 0.0))
            amp = complex(score)
        amplitudes.append(complex(amp))
        basis_labels.append(str(getattr(mem, "node_id", getattr(mem, "id", ""))))

    if not amplitudes:
        raise ValueError("memories must contain at least one candidate")
    if len(basis_labels) != query_observable.shape[0]:
        raise ValueError("observable dimension must match number of memory candidates")

    state = MemoryState(np.asarray(amplitudes, dtype=np.complex128), basis_labels)
    _, collapsed = collapse(state, query_observable)
    return collapsed


__all__ = ["select_collapsed_context"]
