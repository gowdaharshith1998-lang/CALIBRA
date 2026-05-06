"""
Feedback entry points for continual reliability tracking.

This module intentionally does NOT retrain any model. It only updates a belief's
track record (confirmed/contradicted counts), which existing calibration logic
already uses to compute reliability via Laplace smoothing.

Reference:
- Kevin P. Murphy (2012). *Machine Learning: A Probabilistic Perspective*.
  (Posterior mean of Beta–Bernoulli equals a smoothed success rate.)
"""

from __future__ import annotations

from typing import Any


def _resolve_belief_container(network: Any) -> dict[str, Any]:
    """
    Best-effort resolution of the project's belief container.

    Supported shapes (seen in the codebase):
    - net.beliefs : dict[str, Belief]
    - net.network.beliefs : dict[str, Belief]   (wrappers used by MCP tools)
    """
    if hasattr(network, "beliefs") and isinstance(getattr(network, "beliefs"), dict):
        return network.beliefs
    inner = getattr(network, "network", None)
    if inner is not None and hasattr(inner, "beliefs") and isinstance(getattr(inner, "beliefs"), dict):
        return inner.beliefs
    raise TypeError("network does not expose a beliefs dict at .beliefs or .network.beliefs")


def record_outcome(network: Any, belief_id: str, *, confirmed: bool) -> None:
    """
    Record a single outcome event for a belief.

    Updates the belief's reliability track record by calling either
    `belief.confirm()` or `belief.contradict()`.
    """
    beliefs = _resolve_belief_container(network)
    belief = beliefs.get(belief_id)
    if belief is None:
        raise KeyError(f"Unknown belief_id: {belief_id!r}")
    if confirmed:
        belief.confirm()
    else:
        belief.contradict()

