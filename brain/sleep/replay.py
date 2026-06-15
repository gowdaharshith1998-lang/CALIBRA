"""Sleep / replay cycle — hippocampus-inspired rehearsal over episodic traces."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from brain.core.categorical_belief import CategoricalBelief

if TYPE_CHECKING:
    from brain.mcp.tools import CalibraTools

from brain.mcp.feedback import record_feedback
from brain.sleep.contradictions import ContradictionQueue
from brain.sleep.snapshot import save_wm_snapshot, snapshot_path

_LOG = logging.getLogger("calibra.sleep")


@dataclass
class ReplayReport:
    scope: str
    episodes_processed: int
    observations_processed: int
    n_confirmed_bumps: int
    contradictions_logged: int
    consolidation_ran: bool
    snapshot_saved: bool
    yielded_early: bool
    dream_pairs: int


def _classify_observation(
    observation: str,
    tools: CalibraTools,
    scope: str,
    contradiction_queue: ContradictionQueue,
    *,
    match_threshold: float | None = None,
    zone_low: float = 0.28,
) -> tuple[str, str | None]:
    """Return ("confirm"|"contradict"|"skip", belief_name?)."""
    if match_threshold is None:
        match_threshold = float(os.environ.get("CALIBRA_REPLAY_MATCH_THRESH", "0.38"))
    res = tools.recall(
        observation,
        limit=5,
        include_global=(scope == "global"),
    )
    results = list(res.get("results") or [])
    if not results:
        return "skip", None
    top = results[0]
    name = top.get("belief")
    combined = float(
        top.get("combined_score", top.get("similarity", 0.0)) or 0.0,
    )
    if name is None:
        return "skip", None
    if combined >= match_threshold:
        return "confirm", str(name)

    from brain.mcp.persistence import Scope

    net = tools.store.network(Scope(scope))
    b = net.network.beliefs.get(name)
    obs_l = observation.lower()
    # Soft-match band: heuristic contradiction for categorical beliefs
    if zone_low <= combined < match_threshold and isinstance(b, CategoricalBelief) and b.alphas:
        top_cat = max(b.alphas.items(), key=lambda kv: kv[1])[0]
        for cat in b.alphas:
            if cat == top_cat:
                continue
            if str(cat).lower() in obs_l and str(cat).lower() not in top_cat.lower():
                contradiction_queue.append(
                    {
                        "ts": time.time(),
                        "scope": scope,
                        "observation": observation,
                        "belief": name,
                        "reason": "Replay text emphasizes non-dominant category",
                        "recall_similarity": combined,
                    }
                )
                return "contradict", str(name)

    return "skip", None


def sleep_replay_cycle(
    tools: CalibraTools,
    *,
    scope: str = "project",
    episode_count: int | None = None,
    contradiction_queue: ContradictionQueue,
    wm_snapshot_override: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> ReplayReport:
    import random

    n_ep = (
        episode_count
        if episode_count is not None
        else int(os.environ.get("CALIBRA_REPLAY_EPISODES", "10"))
    )
    n_ep = max(1, min(n_ep, 10))

    report = ReplayReport(
        scope=scope,
        episodes_processed=0,
        observations_processed=0,
        n_confirmed_bumps=0,
        contradictions_logged=0,
        consolidation_ran=False,
        snapshot_saved=False,
        yielded_early=False,
        dream_pairs=0,
    )
    eps_store = getattr(tools, "episode_store", None)
    if eps_store is None:
        return report

    now = time.time()
    episodes = eps_store.list_since(scope, since=now - (86400 * 365 * 50), limit=500)
    episodes = sorted(episodes, key=lambda e: e.end_at, reverse=True)[:n_ep]

    for ep in episodes:
        if cancel_event is not None and cancel_event.is_set():
            report.yielded_early = True
            break
        report.episodes_processed += 1
        for obs_text in getattr(ep, "raw_observations", []) or []:
            if cancel_event is not None and cancel_event.is_set():
                report.yielded_early = True
                break
            txt = str(obs_text).strip()
            if not txt:
                continue
            report.observations_processed += 1
            kind, bname = _classify_observation(
                txt,
                tools,
                scope,
                contradiction_queue,
            )
            if kind == "confirm" and bname:
                rr = record_feedback(tools, bname, "confirm", scope=scope, weight=1.0)
                if rr.get("ok"):
                    report.n_confirmed_bumps += 1
            elif kind == "contradict":
                report.contradictions_logged += 1

        if report.yielded_early:
            break

    if not report.yielded_early:
        try:
            tools.consolidate(scope=scope)
            report.consolidation_ran = True
        except Exception as e:
            _LOG.warning("replay consolidation failed: %s", e)

    # Dream substrate: sample two distant beliefs (names only)
    try:
        from brain.mcp.persistence import Scope

        net = tools.store.network(Scope(scope))
        names = list(net.network.beliefs.keys())
        if len(names) >= 2:
            a, b = random.sample(names, 2)
            dream_path = tools.store.config.global_dir / "dream_hints.jsonl"
            dream_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dream_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "a": a, "b": b}) + "\n")
            report.dream_pairs = 1
    except Exception as e:
        _LOG.warning("dream association stub failed: %s", e)

    wm = getattr(tools, "working_memory", None)
    if wm is not None:
        try:
            p = wm_snapshot_override or snapshot_path(tools.store.config.global_dir)
            save_wm_snapshot(wm, p)
            report.snapshot_saved = True
        except Exception as e:
            _LOG.warning("wm snapshot failed: %s", e)

    return report
