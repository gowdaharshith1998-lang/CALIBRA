"""Episodic memory (Phase 5.12)."""

from brain.episodic.consolidator import ConsolidationReport, consolidate_episodes
from brain.episodic.episode import Episode, EpisodeStore, new_episode_id

__all__ = [
    "ConsolidationReport",
    "Episode",
    "EpisodeStore",
    "consolidate_episodes",
    "new_episode_id",
]
