"""
BeliefNetwork — a graph of beliefs connected by weighted edges.

Beliefs are nodes. Edges represent associations between concepts.
When evidence arrives at one belief, surprise propagates along edges
to connected beliefs (weaker, scaled by edge weight).

This is the spreading-activation mechanism that turns isolated belief
atoms into an associative network — the foundation of brain-like memory.

Operations:
  - add_belief(belief): register a node
  - connect(name_a, name_b, weight): add a weighted edge (symmetric)
  - update(name, evidence_value, evidence_precision): update with propagation
  - get(name): retrieve a belief by name
  - neighbors(name): get connected beliefs and edge weights
  - decay_all(rate): decay all beliefs and (optionally) edges
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Union
from collections import defaultdict
import math
import time

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief


# Type alias for any belief type the network can hold
AnyBelief = Union[Belief, CategoricalBelief, OpenCategoricalBelief]

# Floor for edge weights — below this, edge is essentially gone
EDGE_FLOOR = 1e-4

# How much surprise propagates along edges (multiplied by edge weight).
# Lower = more localized updates. Higher = more global propagation.
PROPAGATION_FACTOR = 0.2


@dataclass
class BeliefNetwork:
    """
    A graph of beliefs with weighted associations.
    
    Nodes are stored by name. Edges are stored as a symmetric adjacency dict:
    edges[a][b] == edges[b][a] == weight.
    """
    
    beliefs: dict[str, AnyBelief] = field(default_factory=dict)
    edges: dict[str, dict[str, float]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    n_propagations: int = 0
    
    def add_belief(self, belief: AnyBelief) -> None:
        """Register a belief node. Raises if name already exists."""
        if belief.name in self.beliefs:
            raise ValueError(f"Belief {belief.name!r} already exists in network")
        self.beliefs[belief.name] = belief
    
    def get(self, name: str) -> Optional[AnyBelief]:
        """Retrieve a belief by name, or None if not present."""
        return self.beliefs.get(name)
    
    def has(self, name: str) -> bool:
        """True if a belief with this name exists."""
        return name in self.beliefs
    
    def connect(self, name_a: str, name_b: str, weight: float = 0.5) -> None:
        """
        Create or update a symmetric weighted edge between two beliefs.
        
        weight=1.0: tightly bound concepts (e.g., "Paris" - "France")
        weight=0.5: moderately related (e.g., "Python" - "code")
        weight=0.1: weak association (e.g., "Paris" - "Tokyo")
        """
        if name_a == name_b:
            raise ValueError(f"Cannot connect belief {name_a!r} to itself")
        if name_a not in self.beliefs:
            raise KeyError(f"Belief {name_a!r} not in network")
        if name_b not in self.beliefs:
            raise KeyError(f"Belief {name_b!r} not in network")
        if not 0 <= weight <= 1:
            raise ValueError(f"Edge weight must be in [0, 1], got {weight}")
        
        self.edges[name_a][name_b] = weight
        self.edges[name_b][name_a] = weight
    
    def disconnect(self, name_a: str, name_b: str) -> None:
        """Remove the edge between two beliefs (if it exists)."""
        if name_b in self.edges.get(name_a, {}):
            del self.edges[name_a][name_b]
        if name_a in self.edges.get(name_b, {}):
            del self.edges[name_b][name_a]
    
    def edge_weight(self, name_a: str, name_b: str) -> float:
        """Return the weight of the edge between two beliefs, or 0 if none."""
        return self.edges.get(name_a, {}).get(name_b, 0.0)
    
    def neighbors(self, name: str) -> dict[str, float]:
        """Return {neighbor_name: edge_weight} for a given belief."""
        if name not in self.beliefs:
            raise KeyError(f"Belief {name!r} not in network")
        return dict(self.edges.get(name, {}))
    
    def update(
        self,
        name: str,
        evidence_value,
        evidence_precision_or_weight: float = 1.0,
        propagate: bool = True,
    ) -> dict[str, float]:
        """
        Update a belief with evidence, then propagate scaled evidence to neighbors.
        
        Returns a dict {belief_name: surprise} for all updated beliefs.
        
        For continuous beliefs, evidence_precision_or_weight is the precision.
        For categorical beliefs, it's the evidence weight.
        """
        if name not in self.beliefs:
            raise KeyError(f"Belief {name!r} not in network")
        
        belief = self.beliefs[name]
        surprises = {}
        
        # Update the directly-evidenced belief
        if isinstance(belief, Belief):
            surprises[name] = belief.update(
                evidence_value=float(evidence_value),
                evidence_precision=evidence_precision_or_weight,
            )
        elif isinstance(belief, (CategoricalBelief, OpenCategoricalBelief)):
            surprises[name] = belief.update(
                category=str(evidence_value),
                evidence_weight=evidence_precision_or_weight,
            )
        else:
            raise TypeError(f"Unknown belief type: {type(belief)}")
        
        # Propagate to neighbors with scaled evidence
        if propagate:
            for neighbor_name, edge_weight in self.edges.get(name, {}).items():
                if edge_weight < EDGE_FLOOR:
                    continue
                neighbor = self.beliefs[neighbor_name]
                propagated_strength = (
                    evidence_precision_or_weight * edge_weight * PROPAGATION_FACTOR
                )
                
                # Only propagate if the neighbor matches the evidence type
                # (Gaussian beliefs need a number, categorical needs a string)
                try:
                    if isinstance(neighbor, Belief) and isinstance(evidence_value, (int, float)):
                        surprises[neighbor_name] = neighbor.update(
                            evidence_value=float(evidence_value),
                            evidence_precision=propagated_strength,
                        )
                    elif isinstance(neighbor, (CategoricalBelief, OpenCategoricalBelief)) and isinstance(evidence_value, str):
                        surprises[neighbor_name] = neighbor.update(
                            category=evidence_value,
                            evidence_weight=propagated_strength,
                        )
                    # If types mismatch, we silently skip — the association exists
                    # at the *concept* level, but the evidence type doesn't fit
                    # the neighbor. This is correct: knowing "Paris" doesn't update
                    # a numerical belief about temperature, even if connected.
                except Exception:
                    # Don't let one bad neighbor crash the whole update
                    pass
            
            self.n_propagations += 1
        
        return surprises
    
    def confirm(self, name: str) -> None:
        """Record a confirmation on the belief by name (Phase 4c.1).

        Increments belief.n_confirmed. Used to track historical
        correctness for calibrated_query's reliability gating.
        """
        belief = self.beliefs.get(name)
        if belief is None:
            raise KeyError(f"Belief {name!r} not in network")
        belief.confirm()

    def contradict(self, name: str) -> None:
        """Record a contradiction on the belief by name (Phase 4c.1).

        Increments belief.n_contradicted.
        """
        belief = self.beliefs.get(name)
        if belief is None:
            raise KeyError(f"Belief {name!r} not in network")
        belief.contradict()

    def decay_all(self, rate: float = 0.99, decay_edges: bool = False) -> None:
        """
        Decay all beliefs in the network.
        Optionally also decay edges (weak associations weaken over time).
        """
        if not 0 < rate <= 1:
            raise ValueError(f"decay rate must be in (0, 1], got {rate}")
        
        for belief in self.beliefs.values():
            belief.decay(rate=rate)
        
        if decay_edges:
            edges_to_remove = []
            for a in list(self.edges.keys()):
                for b in list(self.edges[a].keys()):
                    new_weight = self.edges[a][b] * rate
                    if new_weight < EDGE_FLOOR:
                        edges_to_remove.append((a, b))
                    else:
                        self.edges[a][b] = new_weight
            for a, b in edges_to_remove:
                self.edges[a].pop(b, None)
    
    def size(self) -> tuple[int, int]:
        """Return (number_of_beliefs, number_of_unique_edges)."""
        n_nodes = len(self.beliefs)
        # Each undirected edge appears twice in the adjacency dict
        n_edges = sum(len(neighbors) for neighbors in self.edges.values()) // 2
        return (n_nodes, n_edges)
    
    def __repr__(self) -> str:
        n_nodes, n_edges = self.size()
        return (
            f"BeliefNetwork(beliefs={n_nodes}, edges={n_edges}, "
            f"propagations={self.n_propagations})"
        )
