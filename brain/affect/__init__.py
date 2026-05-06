"""Affective tagging for beliefs — valence and arousal.

Parallel registry keyed by ``belief_id`` (does not mutate core ``Belief``).

References:
- Lisa Feldman Barrett (2017). *How Emotions Are Made: The Theory of
  Constructed Emotion*. — Valence/arousal as summary dimensions.
- Antonio R. Damasio (1994). *Descartes' Error: Emotion, Reason, and the
  Human Brain*. — Somatic markers guiding decision-quality.
"""

from brain.affect.registry import AffectRegistry, AffectTag
from brain.affect.persistence import load_registry, save_registry

__all__ = ["AffectTag", "AffectRegistry", "load_registry", "save_registry"]
