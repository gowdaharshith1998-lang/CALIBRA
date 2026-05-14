"""
Hierarchical extension of BeliefNetwork — adds memory vs concept layering.

Architecture:
  - Memory nodes:  specific timestamped observations
  - Concept nodes: abstractions over memories

Edge rules:
  - Memory → Concept: aggregates evidence upward (parent_of relationship)
  - Concept → Concept: associative (sideways propagation, like base network)
  - Memory → Memory: NOT allowed (prevents chaos in the memory layer)

This module wraps a BeliefNetwork and adds level metadata + hierarchical
update logic. The base network is unchanged.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Literal
from collections import defaultdict

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork, AnyBelief


# How much of a memory's evidence flows up to its parent concept.
# 1.0 = full strength. 0.5 = half. We default high because the concept
# IS the aggregation of its memories.
HIERARCHY_AGGREGATION_FACTOR = 0.7

LevelType = Literal["memory", "concept"]


@dataclass
class HierarchicalNetwork:
    """
    A BeliefNetwork augmented with memory/concept layers.
    
    Wraps a BeliefNetwork (composition, not inheritance) and adds:
      - levels[name] -> "memory" or "concept"
      - parent_of: directed memory -> concept edges
      - hierarchical update logic
    """
    
    network: BeliefNetwork = field(default_factory=BeliefNetwork)
    levels: dict[str, str] = field(default_factory=dict)
    # parent_of[memory_name] = (concept_name, edge_weight)
    parents: dict[str, tuple[str, float]] = field(default_factory=dict)
    BELIEF_THRESHOLD: int = 50
    BMR_INTERVAL: int = 10
    _obs_count: int = 0
    _bmr_history: list[dict[str, int]] = field(default_factory=list)
    
    def add_memory(self, belief: AnyBelief) -> None:
        """Add a memory-level belief."""
        self.network.add_belief(belief)
        self.levels[belief.name] = "memory"
        self._retriever_cache = None  # Phase 4a: invalidate index
    
    def add_concept(self, belief: AnyBelief) -> None:
        """Add a concept-level belief."""
        self.network.add_belief(belief)
        self.levels[belief.name] = "concept"
        self._retriever_cache = None  # Phase 4a: invalidate index
    
    def level_of(self, name: str) -> Optional[str]:
        """Return 'memory', 'concept', or None if unknown."""
        return self.levels.get(name)
    
    def link_to_concept(
        self, memory_name: str, concept_name: str, weight: float = 0.7
    ) -> None:
        """
        Link a memory to its parent concept.
        Evidence flows upward (memory updates → concept update),
        not sideways or downward.
        """
        if memory_name not in self.network.beliefs:
            raise KeyError(f"Memory {memory_name!r} not in network")
        if concept_name not in self.network.beliefs:
            raise KeyError(f"Concept {concept_name!r} not in network")
        if self.levels.get(memory_name) != "memory":
            raise ValueError(f"{memory_name!r} is not a memory node")
        if self.levels.get(concept_name) != "concept":
            raise ValueError(f"{concept_name!r} is not a concept node")
        if not 0 <= weight <= 1:
            raise ValueError(f"Edge weight must be in [0, 1], got {weight}")
        
        self.parents[memory_name] = (concept_name, weight)
    
    def connect_concepts(
        self, name_a: str, name_b: str, weight: float = 0.5
    ) -> None:
        """
        Create a sideways associative edge between two concepts.
        Uses the underlying BeliefNetwork's edge system.
        """
        if self.levels.get(name_a) != "concept":
            raise ValueError(f"{name_a!r} is not a concept node")
        if self.levels.get(name_b) != "concept":
            raise ValueError(f"{name_b!r} is not a concept node")
        self.network.connect(name_a, name_b, weight=weight)
    
    def update_memory(
        self,
        memory_name: str,
        evidence_value,
        evidence_weight: float = 1.0,
    ) -> dict[str, float]:
        """
        Update a memory node and aggregate evidence upward to its concept.
        Concepts propagate sideways via base network rules.
        
        Returns dict of {belief_name: surprise} for everything updated.
        """
        if self.levels.get(memory_name) != "memory":
            raise ValueError(f"{memory_name!r} is not a memory node")
        
        # Memory layer doesn't propagate sideways to other memories.
        surprises = self.network.update(
            memory_name,
            evidence_value=evidence_value,
            evidence_precision_or_weight=evidence_weight,
            propagate=False,
        )
        
        # Aggregate evidence upward to parent concept (if any)
        if memory_name in self.parents:
            concept_name, edge_weight = self.parents[memory_name]
            aggregated_strength = (
                evidence_weight * edge_weight * HIERARCHY_AGGREGATION_FACTOR
            )
            # Concept update DOES propagate sideways to associated concepts
            concept_surprises = self.network.update(
                concept_name,
                evidence_value=evidence_value,
                evidence_precision_or_weight=aggregated_strength,
                propagate=True,
            )
            surprises.update(concept_surprises)
        
        return surprises
    
    def update_concept(
        self,
        concept_name: str,
        evidence_value,
        evidence_weight: float = 1.0,
    ) -> dict[str, float]:
        """
        Update a concept directly (not via a memory).
        Propagates sideways to associated concepts but NOT downward to memories.
        """
        if self.levels.get(concept_name) != "concept":
            raise ValueError(f"{concept_name!r} is not a concept node")
        
        return self.network.update(
            concept_name,
            evidence_value=evidence_value,
            evidence_precision_or_weight=evidence_weight,
            propagate=True,
        )
    
    def memories_supporting(self, concept_name: str) -> list[str]:
        """Return names of memory nodes that link to this concept."""
        return [m for m, (c, _) in self.parents.items() if c == concept_name]
    
    def concept_for(self, memory_name: str) -> Optional[str]:
        """Return the concept name a memory links to, or None."""
        if memory_name in self.parents:
            return self.parents[memory_name][0]
        return None
    
    def size(self) -> dict:
        """Return shape: counts of memories, concepts, parent-edges, sideways-edges."""
        n_memories = sum(1 for L in self.levels.values() if L == "memory")
        n_concepts = sum(1 for L in self.levels.values() if L == "concept")
        n_parent_edges = len(self.parents)
        _, n_sideways = self.network.size()
        return {
            "memories": n_memories,
            "concepts": n_concepts,
            "parent_edges": n_parent_edges,
            "sideways_edges": n_sideways,
        }
    

    # --- Phase 4a: lazy retriever for find_nearest_belief() and observe() ---

    _retriever_cache: "Optional[object]" = None

    def _get_retriever(self):
        """Lazy-build a BeliefRetriever over the current beliefs."""
        from brain.llm.belief_retrieval import BeliefRetriever
        if self._retriever_cache is None:
            self._retriever_cache = BeliefRetriever(self)
        return self._retriever_cache

    def _invalidate_retriever(self) -> None:
        """Force the next find_nearest_belief() call to rebuild the index."""
        self._retriever_cache = None

    def find_nearest_belief(self, query: str):
        """Return (belief_name, cosine_similarity) of the nearest belief.

        Returns (None, 0.0) if the network is empty.
        Phase 4a: used by observe() for routing.
        """
        if not self.network.beliefs:
            return (None, 0.0)
        retriever = self._get_retriever()
        matches = retriever.find(question=query, top_k=1)
        if not matches:
            return (None, 0.0)
        m = matches[0]
        return (m.name, m.score)

    def observe(self, *, hint: str, value):
        """Process an incoming observation. Phase 4a public API.

        See brain.core.observe.observe() for details.
        Keyword-only args (hint, value) — explicit at every call site.
        """
        from brain.core.observe import observe as _observe_fn
        result = _observe_fn(self, hint=hint, value=value)
        from brain.core.bmr import bmr_sweep
        self._obs_count = getattr(self, "_obs_count", 0) + 1
        if (
            len(self.network.beliefs) >= self.BELIEF_THRESHOLD
            and self._obs_count % self.BMR_INTERVAL == 0
        ):
            before_count = len(self.network.beliefs)
            bmr_sweep(self)
            self._bmr_history.append(
                {
                    "obs_count": self._obs_count,
                    "before": before_count,
                    "after": len(self.network.beliefs),
                    "merged": before_count - len(self.network.beliefs),
                }
            )
        self._invalidate_retriever()
        return result

    def refined_observe(self, observation, **kwargs):
        """Phase 4d: iterative refinement around routing → check → re-rank.

        observation = (hint, value) tuple. See brain.core.refinement.refined_observe
        for the loop logic and return-dict shape.
        """
        from brain.core.refinement import refined_observe
        return refined_observe(self, observation, **kwargs)

    def __repr__(self) -> str:
        s = self.size()
        return (
            f"HierarchicalNetwork(memories={s['memories']}, "
            f"concepts={s['concepts']}, parents={s['parent_edges']}, "
            f"sideways={s['sideways_edges']})"
        )
