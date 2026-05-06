"""
Continual learning hooks — online belief reliability updates.

This module provides a small, $0, deterministic "continual learning" substrate:
given accept/reject (confirm/contradict) feedback events, it updates a belief's
reliability track record using the Beta–Bernoulli conjugate model.

Reference:
- Kevin P. Murphy (2012). *Machine Learning: A Probabilistic Perspective*.
  (Beta–Bernoulli conjugacy; posterior mean as a smoothed success-rate.)
"""

from .online_beta import BetaPosterior, update, update_many
from .feedback import record_outcome

__all__ = [
    "BetaPosterior",
    "record_outcome",
    "update",
    "update_many",
]

