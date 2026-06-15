"""Quantum memory modules."""

from .amplitude import MemoryAmplitude
from .collapse import CollapsedContext, LegacyAmplitude, collapse, collapse_nodes
from .context_selector import select_collapsed_context
from .interference import InterferenceProfile, compute_interference, interfere
from .phase import evolve_phase
from .state import MemoryState, NodeState
from .traversal import QuantumTraversalResult, build_ring_adjacency, quantum_walk, traverse_memory

__all__ = [
    "MemoryState",
    "NodeState",
    "MemoryAmplitude",
    "CollapsedContext",
    "LegacyAmplitude",
    "collapse",
    "collapse_nodes",
    "compute_interference",
    "InterferenceProfile",
    "interfere",
    "QuantumTraversalResult",
    "build_ring_adjacency",
    "evolve_phase",
    "quantum_walk",
    "traverse_memory",
    "select_collapsed_context",
]
