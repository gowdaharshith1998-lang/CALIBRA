"""Quantum memory modules."""

from .state import MemoryState, NodeState
from .amplitude import MemoryAmplitude
from .collapse import CollapsedContext, LegacyAmplitude, collapse, collapse_nodes
from .interference import InterferenceProfile, interfere, compute_interference
from .phase import evolve_phase
from .traversal import QuantumTraversalResult, build_ring_adjacency, quantum_walk, traverse_memory
from .context_selector import select_collapsed_context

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
