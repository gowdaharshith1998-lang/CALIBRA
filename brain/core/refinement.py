"""
Phase 4d — looped belief refinement (Parcae-inspired).

Single-pass observe() handles clear cases. Ambiguous evidence — where two
or more candidate beliefs are nearly equally good fits — needs multiple
passes through routing → check → re-rank to converge.

Inspired by recurrent-depth transformer research (Parcae 2026, OpenMythos).

API:
  refined_observe(network, observation, max_loops=5, convergence_threshold=0.01)

Where:
  network: HierarchicalNetwork (where the BeliefRetriever and observe() live).
  observation: (hint, value) tuple. Phase 4d's settled signature.

Returns a metadata dict; caller can inspect convergence behaviour.
"""

from __future__ import annotations
import math
from typing import Tuple

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief


# Top-K candidates to consider in the initial loop. Expanded with 2-hop
# neighbors of the current top candidate on subsequent loops if no
# convergence yet.
_INITIAL_TOP_K = 3


def _surprise_under(belief, value) -> float:
    """Compute -log P(value | belief). Returns inf on type mismatch or
    any computation failure so mismatched candidates fall to the bottom
    of the ranking without breaking the loop."""
    try:
        if isinstance(belief, Belief) and isinstance(value, (int, float)):
            return float(belief.surprise(float(value)))
        if isinstance(belief, (CategoricalBelief, OpenCategoricalBelief)) and isinstance(value, str):
            return float(belief.surprise(value))
    except Exception:
        return float("inf")
    return float("inf")


def _two_hop_neighbors(network, name: str) -> set:
    """Return the set of 2-hop neighbor belief names of `name`. Excludes
    `name` itself and its 1-hop neighbors. Empty set for orphan nodes."""
    net = network.network
    if name not in net.beliefs:
        return set()
    one_hop = set(net.neighbors(name).keys())
    two_hop = set()
    for n1 in one_hop:
        for n2 in net.neighbors(n1).keys():
            if n2 != name and n2 not in one_hop:
                two_hop.add(n2)
    return two_hop


def _commit(network, belief_name: str, value) -> None:
    """Actually apply the observation to the chosen belief via the
    underlying BeliefNetwork.update(). Mirrors the type dispatch in
    network.update()."""
    net = network.network
    belief = net.beliefs[belief_name]
    if isinstance(belief, Belief):
        net.update(belief_name, float(value))
    else:
        net.update(belief_name, str(value))
    # Routing changed; bust the retriever cache the same way observe() does.
    network._invalidate_retriever()


def _fallback_result(network, hint: str, value, n_loops: int) -> dict:
    """Run single-pass observe() and package a fallback return dict."""
    result = network.observe(hint=hint, value=value)
    return {
        "belief_name": result.belief_name,
        "n_loops_used": n_loops,
        "converged": False,
        "fallback_used": True,
        "final_routing_score": float(result.similarity),
    }


def refined_observe(
    network,
    observation: Tuple[str, object],
    max_loops: int = 5,
    convergence_threshold: float = 0.01,
) -> dict:
    """Iterative refinement around routing → check → re-rank.

    See module docstring. observation = (hint, value).

    Loop:
      1. Score current candidate set by surprise(value).
      2. If top candidate's margin over runner-up exceeds
         convergence_threshold, commit.
      3. Else if the top candidate is the same as the previous loop's top,
         commit (stable convergence).
      4. Otherwise expand candidate set with 2-hop neighbors of the
         current top and try again.
      5. If max_loops exhausted, fall back to single-pass observe().
    """
    hint, value = observation

    # Seed candidate set: top-K by retriever similarity.
    retriever = network._get_retriever()
    matches = retriever.find(question=hint, top_k=_INITIAL_TOP_K)
    if not matches:
        # Empty network — single-pass observe will spawn. Treat as fallback
        # since refinement's iterative loop has nothing to refine.
        return _fallback_result(network, hint, value, n_loops=1)

    candidates = {m.name: m.score for m in matches}
    last_top = None

    for loop in range(max_loops):
        n_loops = loop + 1

        # 1. Score every candidate by surprise of `value` under it.
        scored = [
            (name, sim, _surprise_under(network.network.beliefs[name], value))
            for name, sim in candidates.items()
            if name in network.network.beliefs
        ]
        # Lower surprise = better fit.
        scored.sort(key=lambda x: x[2])
        top_name, top_sim, top_surprise = scored[0]
        runner_up_surprise = scored[1][2] if len(scored) > 1 else float("inf")

        # 2. Unambiguous best — commit. Skip when top itself is inf
        # (every candidate type-mismatched / unscoreable); let the loop
        # exhaust and fall back rather than commit a meaningless choice.
        margin = runner_up_surprise - top_surprise
        if not math.isinf(top_surprise) and (
            math.isinf(runner_up_surprise) or margin > convergence_threshold
        ):
            _commit(network, top_name, value)
            return {
                "belief_name": top_name,
                "n_loops_used": n_loops,
                "converged": True,
                "fallback_used": False,
                "final_routing_score": float(top_sim),
            }

        # 3. Stable top across two loops — commit (unless top is inf).
        if last_top == top_name and not math.isinf(top_surprise):
            _commit(network, top_name, value)
            return {
                "belief_name": top_name,
                "n_loops_used": n_loops,
                "converged": True,
                "fallback_used": False,
                "final_routing_score": float(top_sim),
            }

        # 4. Expand: add 2-hop neighbors of the current top, and re-loop.
        last_top = top_name
        for nb in _two_hop_neighbors(network, top_name):
            candidates.setdefault(nb, 0.0)

    # 5. Max loops reached without convergence — fall back.
    return _fallback_result(network, hint, value, n_loops=max_loops)
