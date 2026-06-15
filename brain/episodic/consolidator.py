"""Temporal clustering → episodes (Phase 5.12, summarizer optional)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from brain.episodic.episode import Episode, EpisodeStore, new_episode_id


@dataclass
class ConsolidationReport:
    n_episodes_created: int
    scope: str


def consolidate_episodes(
    scope: str,
    observations: list[tuple[float, str, list[str]]],
    store: EpisodeStore,
    *,
    min_gap_s: float = 300.0,
    max_gap_s: float = 1800.0,
    summary_fn: Callable[[list[str]], str] | None = None,
) -> ConsolidationReport:
    """Cluster by time gaps; optional ``summary_fn`` for LLM summaries (Haiku in prod)."""
    if len(observations) < 3:
        return ConsolidationReport(n_episodes_created=0, scope=scope)
    observations = sorted(observations, key=lambda x: x[0])
    clusters: list[list[tuple[float, str, list[str]]]] = []
    cur: list[tuple[float, str, list[str]]] = [observations[0]]
    for prev, nxt in zip(observations, observations[1:], strict=False):
        dt = nxt[0] - prev[0]
        if dt <= min_gap_s or (dt <= max_gap_s and set(prev[2]) & set(nxt[2])):
            cur.append(nxt)
        else:
            clusters.append(cur)
            cur = [nxt]
    clusters.append(cur)

    n = 0
    summary_fn = summary_fn or (lambda texts: " | ".join(texts[:3])[:500])
    for cl in clusters:
        if len(cl) < 3:
            continue
        texts = [c[1] for c in cl]
        rels: list[str] = []
        for c in cl:
            rels.extend(c[2])
        ep = Episode(
            episode_id=new_episode_id(),
            scope=scope,
            summary=summary_fn(texts),
            start_at=cl[0][0],
            end_at=cl[-1][0],
            observation_count=len(cl),
            related_belief_ids=list(dict.fromkeys(rels)),
            raw_observations=texts,
            metadata={"created_at": time.time()},
        )
        store.insert(ep)
        n += 1
    return ConsolidationReport(n_episodes_created=n, scope=scope)
