"""CalibraTools — pure-Python implementations of the 8 MCP tools.

These functions are decoupled from the MCP transport so they can be unit-
tested without spinning up a server. brain/mcp/server.py wires them into
the FastMCP app.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from brain.core.belief import Belief
from brain.core.calibration import CalibrationResult, calibrated_query
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.episodic.episode import EpisodeStore
from brain.extraction.base import Extractor, Triple
from brain.extraction.regex import RegexExtractor
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore, Scope
from brain.working_memory.store import WorkingMemory


def _ensure_added(net: HierarchicalNetwork, hint: str, value: Any) -> str:
    """Add a belief if needed and return its actual name. Treats hints as
    memory-level when newly added (matches the rest of Calibra's defaults).

    Uses the standard observe() router so similar hints merge with
    existing beliefs.
    """
    # If exact name already exists, just observe it.
    if hint in net.network.beliefs:
        result = net.observe(hint=hint, value=value)
        return result.belief_name

    # Otherwise, fast-path: add as memory-level then observe so the level
    # is tracked correctly. observe() may end up routing to a similar
    # existing belief; in that case the placeholder we just added is
    # superfluous, so we only add if the network is empty (no nearest).
    nearest, _sim = net.find_nearest_belief(hint)
    if nearest is None:
        # Spawn the belief as memory-level so HierarchicalNetwork tracks it.
        if isinstance(value, (int, float)):
            b: Any = Belief(name=hint, mu=float(value), tau=1.0)
        else:
            b = CategoricalBelief(name=hint, alphas={str(value): 2.0})
        net.add_memory(b)
        return b.name

    result = net.observe(hint=hint, value=value)
    return result.belief_name


@dataclass
class CalibraTools:
    """The eight Calibra MCP tools, as plain methods.

    Each method returns a JSON-serialisable dict. Server wrapper just
    forwards args and serialises the return value.
    """

    store: BrainStore
    queue: ExtractionQueue
    regex_extractor: Extractor

    # Optional async LLM extractor — Phase 6.1 hook point. When None, the
    # queue accumulates items but they are never processed (drainer is a
    # no-op). Setting this attaches the LLM caller.
    llm_extractor: Extractor | None = None

    # Optional reference to the BackgroundDrainer (Phase 5.1b). When set,
    # drain_queue() forwards to drainer.drain_now() instead of running the
    # legacy single-threaded handler. Set by server.py at boot.
    drainer: Any | None = None

    working_memory: WorkingMemory | None = None
    episode_store: EpisodeStore | None = None
    contradiction_queue: Any | None = None
    curiosity_store: Any | None = None
    last_observation_at: float = field(default_factory=lambda: time.time())
    sleeping_active: bool = False
    sleep_last_report: dict = field(default_factory=dict)

    def _touch_observation(self) -> None:
        """Phase 5.13: idle / sleep loop watches this timestamp."""
        self.last_observation_at = time.time()
        dr = getattr(self, "drainer", None)
        ev = getattr(dr, "_sleep_wake_evt", None) if dr is not None else None
        if ev is not None:
            ev.set()

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def observe(self, hint: str, value: Any, scope: str = "project") -> dict:
        """Direct programmatic observation."""
        s = _scope(scope)
        net = self.store.network(s)
        belief_name = _ensure_added(net, hint, value)
        self.store.mark_observed(s)
        self._touch_observation()
        return {"ok": True, "belief": belief_name, "scope": s.value}

    def observe_text(self, text: str, scope: str = "project") -> dict:
        """Run RegexExtractor synchronously, queue text for async LLM."""
        s = _scope(scope)
        net = self.store.network(s)
        triples = self.regex_extractor.extract(text)
        accepted: list[dict] = []
        for t in triples:
            if t.confidence < 0.6:
                continue
            hint = f"{t.subject}_{t.predicate}"
            try:
                _ensure_added(net, hint, t.object)
                self.store.mark_observed(s)
                accepted.append(
                    {
                        "subject": t.subject,
                        "predicate": t.predicate,
                        "object": t.object,
                        "confidence": t.confidence,
                    }
                )
            except Exception as e:
                accepted.append({"error": str(e), "subject": t.subject})
        # Queue for async LLM extraction
        self.queue.enqueue(text, scope=s.value, project_dir=os.getcwd())
        self._touch_observation()
        return {
            "ok": True,
            "scope": s.value,
            "regex_triples": accepted,
            "queued_for_llm": True,
            "queue_depth": self.queue.depth(),
        }

    def observe_global(self, hint: str, value: Any) -> dict:
        """Explicitly write to the GLOBAL brain."""
        return self.observe(hint=hint, value=value, scope="global")

    def query(self, belief_name: str, value: Any = None) -> dict:
        """Calibrated query against the project brain (or global if not present)."""
        # Project takes precedence; fall back to global.
        if belief_name in self.store.project_brain.network.beliefs:
            net = self.store.project_brain
            scope = "project"
        elif belief_name in self.store.global_brain.network.beliefs:
            net = self.store.global_brain
            scope = "global"
        else:
            return {
                "ok": True,
                "scope": None,
                "state": "unknown",
                "confidence": 0.0,
                "reasoning": f"No belief named {belief_name!r} in either brain.",
            }
        result: CalibrationResult = calibrated_query(net, belief_name, value)
        return {
            "ok": True,
            "scope": scope,
            "state": result.state.value,
            "confidence": float(result.confidence),
            "surprise": (None if result.surprise != result.surprise else float(result.surprise)),
            "free_energy": float(result.free_energy),
            "reasoning": result.reasoning,
        }

    def recall(self, topic: str, limit: int = 5, include_global: bool = True) -> dict:
        """Top-K relevant beliefs from project (and optionally global)."""
        results: list[dict] = []
        per_brain = max(limit, 1)
        results.extend(self._recall_in(self.store.project_brain, "project", topic, per_brain))
        if include_global:
            results.extend(self._recall_in(self.store.global_brain, "global", topic, per_brain))

        # Combined ranking: similarity × confidence × reliability.
        for r in results:
            r["combined_score"] = r["similarity"] * r["confidence"] * r["reliability"]
        results.sort(key=lambda r: r["combined_score"], reverse=True)
        return {"ok": True, "topic": topic, "results": results[:limit]}

    def _recall_in(
        self,
        net: HierarchicalNetwork,
        scope_name: str,
        topic: str,
        k: int,
    ) -> list[dict]:
        if not net.network.beliefs:
            return []
        try:
            from brain.llm.belief_retrieval import BeliefRetriever

            retriever = BeliefRetriever(net)
            matches = retriever.find(question=topic, top_k=k)
        except Exception:
            return []
        out: list[dict] = []
        for m in matches:
            b = net.network.beliefs[m.name]
            confidence = float(b.confidence()) if hasattr(b, "confidence") else 0.0
            reliability = float(b.reliability()) if hasattr(b, "reliability") else 1.0
            out.append(
                {
                    "belief": m.name,
                    "scope": scope_name,
                    "description": m.description,
                    "similarity": float(m.score),
                    "confidence": confidence,
                    "reliability": reliability,
                    "summary": _belief_summary(b),
                }
            )
        return out

    def status(self) -> dict:
        """Brain stats: counts, mean confidence, queue depth."""
        g = self.store.global_brain
        p = self.store.project_brain
        return {
            "ok": True,
            "n_beliefs_global": len(g.network.beliefs),
            "n_beliefs_project": len(p.network.beliefs),
            "mean_confidence": _mean_confidence([g, p]),
            "mean_reliability": _mean_reliability([g, p]),
            "n_high_confidence": _count(
                lambda b: getattr(b, "confidence", lambda: 0)() >= 0.8, [g, p]
            ),
            "n_volatile": _count(
                lambda b: (
                    getattr(b, "n_updates", 0) >= 5 and getattr(b, "confidence", lambda: 1)() < 0.5
                ),
                [g, p],
            ),
            "queue_depth": self.queue.depth(),
        }

    def list_beliefs(
        self, scope: str = "project", limit: int = 50, min_confidence: float = 0.0
    ) -> dict:
        """Inspection: list beliefs in a scope."""
        s = _scope(scope)
        net = self.store.network(s)
        items: list[dict] = []
        for name, b in net.network.beliefs.items():
            conf = float(b.confidence()) if hasattr(b, "confidence") else 0.0
            if conf < min_confidence:
                continue
            items.append(
                {
                    "name": name,
                    "confidence": conf,
                    "level": net.levels.get(name),
                    "summary": _belief_summary(b),
                }
            )
        items.sort(key=lambda r: r["confidence"], reverse=True)
        return {"ok": True, "scope": s.value, "beliefs": items[:limit]}

    def forget(self, belief_name: str, scope: str = "project") -> dict:
        """Explicit deletion."""
        s = _scope(scope)
        net = self.store.network(s)
        if belief_name not in net.network.beliefs:
            return {"ok": False, "error": f"no such belief in {s.value}"}
        del net.network.beliefs[belief_name]
        net.levels.pop(belief_name, None)
        net.parents.pop(belief_name, None)
        # Drop edges referencing this belief (edges is dict[str, dict[str, float]]).
        edges = net.network.edges
        for neighbor in list(edges.get(belief_name, {}).keys()):
            edges.get(neighbor, {}).pop(belief_name, None)
        edges.pop(belief_name, None)
        try:
            net._invalidate_retriever()
        except AttributeError:
            pass
        # Force a save so the deletion is durable immediately.
        if s == Scope.GLOBAL:
            self.store._save_global()
        else:
            self.store._save_project()
        return {"ok": True, "scope": s.value, "deleted": belief_name}

    # ------------------------------------------------------------------
    # Async drain (called by server background task / hooks / scripts)
    # ------------------------------------------------------------------

    def consolidate(
        self,
        scope: str = "project",
        similarity_threshold: float = 0.92,
        dry_run: bool = False,
    ) -> dict:
        """Phase 5.7: collapse near-duplicate beliefs in a single scope.

        Per-scope only — never merges across global / project. Run twice
        (scope="project" then scope="global") to consolidate both.
        """
        from brain.consolidation import consolidate_brain

        s = _scope(scope)
        net = self.store.network(s)
        report = consolidate_brain(
            net,
            similarity_threshold=similarity_threshold,
            dry_run=dry_run,
        )
        if not dry_run and report.n_beliefs_merged > 0:
            if s == Scope.GLOBAL:
                self.store._save_global()
            else:
                self.store._save_project()
        return {
            "ok": True,
            "scope": s.value,
            "dry_run": dry_run,
            "n_clusters_found": report.n_clusters_found,
            "n_beliefs_merged": report.n_beliefs_merged,
            "n_beliefs_remaining": report.n_beliefs_remaining,
            "merge_log": report.merge_log,
        }

    def feedback(
        self,
        belief_name: str,
        kind: str,
        scope: str = "project",
        weight: float = 1.0,
    ) -> dict:
        """Phase 5.5: explicit user feedback on a belief.

        kind="confirm" increments n_confirmed; kind="contradict" increments
        n_contradicted. Reliability tracks via the Phase 4c.1 Laplace formula
        already on each belief class. Weight is capped at 10.0.
        """
        from brain.mcp.feedback import record_feedback

        return record_feedback(self, belief_name, kind, scope=scope, weight=weight)

    def recall_agent(self, task_description: str, limit: int = 5) -> dict:
        """Phase 6.0c: ranked agents from the global brain for a task."""
        from brain.mcp.agent_library import recall_agent as _impl

        return _impl(self, task_description, limit=limit)

    def drain_queue(self, max_items: int | None = None) -> int:
        """Process pending queue items via the configured LLM extractor.

        Phase 5.1b: when a BackgroundDrainer is attached, forward to it so
        we share the bounded-concurrency semaphore and idempotency model.
        Otherwise, fall back to the single-threaded legacy handler that
        drives whatever Extractor is on llm_extractor (None → no-op).
        """
        if self.drainer is not None:
            return self.drainer.drain_now(max_items=max_items)
        if self.llm_extractor is None:
            return 0
        ex = self.llm_extractor
        store = self.store

        def handler(item) -> list[Triple]:
            triples = ex.extract(item.text)
            scope = Scope(item.scope)
            net = store.network(scope)
            for t in triples:
                if t.confidence < 0.6:
                    continue
                hint = f"{t.subject}_{t.predicate}"
                # Dedupe: skip if (subject, predicate) is already present
                if hint in net.network.beliefs:
                    continue
                _ensure_added(net, hint, t.object)
                store.mark_observed(scope)
            return triples

        return self.queue.drain(handler, max_items=max_items)

    # ------------------------------------------------------------------
    # Working memory tools (Phase 5.11)
    # ------------------------------------------------------------------

    def working_memory_add(self, content: str, related_beliefs: list[str] | None = None) -> dict:
        """Phase 5.11: add an item to working memory."""
        if self.working_memory is None:
            return {"ok": False, "error": "working_memory disabled"}
        iid = self.working_memory.add(content, related_beliefs)
        return {"ok": True, "item_id": iid}

    def working_memory_list(self, threshold: float = 0.1) -> dict:
        if self.working_memory is None:
            return {"ok": False, "error": "working_memory disabled", "items": []}
        items = self.working_memory.list_active(threshold=threshold)
        return {
            "ok": True,
            "items": [
                {
                    "item_id": it.item_id,
                    "content": it.content,
                    "activation": it.activation,
                    "related_belief_ids": it.related_belief_ids,
                }
                for it in items
            ],
        }

    def working_memory_consolidate(self, item_id: str) -> dict:
        if self.working_memory is None:
            return {"ok": False, "error": "working_memory disabled"}
        try:
            belief = self.working_memory.consolidate_to_long_term(item_id, self)
            return {"ok": True, "belief": belief}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ------------------------------------------------------------------
    # Episodic tools (Phase 5.12)
    # ------------------------------------------------------------------

    def episodes_list(self, since: float = 0.0, limit: int = 50, scope: str = "project") -> dict:
        if self.episode_store is None:
            return {"ok": False, "error": "episodes disabled", "episodes": []}
        eps = self.episode_store.list_since(scope, since, limit=limit)
        return {
            "ok": True,
            "episodes": [
                {
                    "episode_id": e.episode_id,
                    "summary": e.summary,
                    "start_at": e.start_at,
                    "end_at": e.end_at,
                }
                for e in eps
            ],
        }

    def episodes_recall(self, query: str, scope: str = "project", limit: int = 20) -> dict:
        if self.episode_store is None:
            return {"ok": False, "error": "episodes disabled", "episodes": []}
        eps = self.episode_store.recall_substring(scope, query, limit=limit)
        return {
            "ok": True,
            "episodes": [{"episode_id": e.episode_id, "summary": e.summary} for e in eps],
        }

    # ------------------------------------------------------------------
    # Sleep / replay (Phase 5.13)
    # ------------------------------------------------------------------

    def sleep_status(self) -> dict:
        return {
            "ok": True,
            "sleeping": bool(self.sleeping_active),
            "last_observation_at": float(self.last_observation_at),
            "last_replay": dict(self.sleep_last_report or {}),
        }

    def sleep_force_replay(self, scope: str = "project") -> dict:
        from brain.sleep.replay import sleep_replay_cycle

        cq = self.contradiction_queue
        if cq is None:
            return {"ok": False, "error": "contradiction_queue disabled"}
        self.sleeping_active = True
        try:
            rep = sleep_replay_cycle(
                self,
                scope=scope,
                contradiction_queue=cq,
            )
            d = {
                "scope": rep.scope,
                "episodes_processed": rep.episodes_processed,
                "observations_processed": rep.observations_processed,
                "n_confirmed_bumps": rep.n_confirmed_bumps,
                "contradictions_logged": rep.contradictions_logged,
                "consolidation_ran": rep.consolidation_ran,
                "snapshot_saved": rep.snapshot_saved,
                "yielded_early": rep.yielded_early,
                "dream_pairs": rep.dream_pairs,
            }
            self.sleep_last_report = d
            return {"ok": True, "report": d}
        finally:
            self.sleeping_active = False

    # ------------------------------------------------------------------
    # Associative recall (Phase 5.14)
    # ------------------------------------------------------------------

    def recall_associative(self, query: str, beta: float = 8.0, scope: str = "project") -> dict:
        from brain.associative.hopfield import hopfield_recall

        return hopfield_recall(self, query=query, beta=beta, scope=scope)

    # ------------------------------------------------------------------
    # Curiosity (Phase 5.15)
    # ------------------------------------------------------------------

    def curiosity_top_k(self, k: int = 10) -> dict:
        if self.curiosity_store is None:
            return {"ok": False, "error": "curiosity disabled", "questions": []}
        rows = self.curiosity_store.top_pending(k=k)
        return {"ok": True, "questions": rows}

    def curiosity_answer(self, question_id: str, answer: str) -> dict:
        if self.curiosity_store is None:
            return {"ok": False, "error": "curiosity disabled"}
        row = self.curiosity_store.mark_answered(question_id, answer)
        if row is None:
            return {"ok": False, "error": "unknown question_id"}
        self.observe_text(
            f"Curiosity answer for belief {row.get('related_belief_id')}: {answer}",
            scope="project",
        )
        return {"ok": True, "question_id": question_id, "status": "answered"}


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────


def _scope(s: str) -> Scope:
    if s not in ("global", "project"):
        raise ValueError(f"scope must be 'global' or 'project', got {s!r}")
    return Scope(s)


def _belief_summary(b: Any) -> dict:
    if isinstance(b, Belief):
        return {
            "type": "Belief",
            "mu": float(b.mu),
            "tau": float(b.tau),
            "n_updates": int(getattr(b, "n_updates", 0)),
        }
    if isinstance(b, CategoricalBelief):
        # Top mode + counts
        if b.alphas:
            top = max(b.alphas.items(), key=lambda kv: kv[1])
            return {
                "type": "Categorical",
                "top": top[0],
                "alpha": float(top[1]),
                "n_categories": len(b.alphas),
            }
        return {"type": "Categorical", "n_categories": 0}
    return {"type": type(b).__name__}


def _mean_confidence(brains) -> float:
    confs = []
    for net in brains:
        for b in net.network.beliefs.values():
            if hasattr(b, "confidence"):
                confs.append(float(b.confidence()))
    return sum(confs) / len(confs) if confs else 0.0


def _mean_reliability(brains) -> float:
    rels = []
    for net in brains:
        for b in net.network.beliefs.values():
            if hasattr(b, "reliability"):
                rels.append(float(b.reliability()))
    return sum(rels) / len(rels) if rels else 1.0


def _count(pred, brains) -> int:
    n = 0
    for net in brains:
        for b in net.network.beliefs.values():
            try:
                if pred(b):
                    n += 1
            except Exception:
                pass
    return n


def make_default_tools(store: BrainStore, queue: ExtractionQueue) -> CalibraTools:
    """Convenience factory used by the server entry point."""
    from brain.curiosity.store import CuriosityStore
    from brain.sleep.contradictions import ContradictionQueue
    from brain.sleep.snapshot import load_wm_snapshot, snapshot_path

    ep = EpisodeStore(store.config.global_dir / "episodes.db")
    cq = ContradictionQueue(store.config.global_dir / "replay_contradictions.jsonl")
    wm = WorkingMemory()
    load_wm_snapshot(wm, snapshot_path(store.config.global_dir))
    return CalibraTools(
        store=store,
        queue=queue,
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        working_memory=wm,
        episode_store=ep,
        contradiction_queue=cq,
        curiosity_store=CuriosityStore(store.config.global_dir / "curiosity.db"),
    )
