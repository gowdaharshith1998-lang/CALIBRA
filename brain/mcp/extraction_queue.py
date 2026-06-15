"""ExtractionQueue — append-only JSONL queue for async LLM extraction.

The queue is intentionally simple: every observe_text() call appends one
line to ~/.calibra/queue.jsonl. A separate drainer reads pending lines,
runs an LLM extractor on each, and applies any new triples back to the
brain. Phase 6.0 ships the queue + drainer infra; Phase 6.1 wires a real
LLM caller. The default extractor is a no-op stub so the server can run
without an LLM available.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from brain.extraction.base import ExtractionError, Extractor, Triple

if TYPE_CHECKING:
    from brain.mcp.tools import CalibraTools


@dataclass
class QueueItem:
    """One line in the extraction queue.

    `status` defaults to "pending". Phase 5.1b BackgroundDrainer flips it to
    "drained" on success, "failed" if the extractor raised
    ExtractionError. Pre-Phase-5.1b queue files lack the `status` key —
    `_read_items` handles that via dict-tolerant construction below.
    """

    text: str
    scope: str  # "global" | "project"
    enqueued_at: float
    project_dir: str  # which project this came from
    status: str = "pending"


class ExtractionQueue:
    """Append-only JSONL queue with a non-destructive drain.

    Drainer reads from the start of the file, processes each item,
    and tracks how many have been processed. After a drain, processed
    items are pruned by rewriting the file with only the unprocessed
    tail. This avoids unbounded growth without complicating the writer.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def enqueue(self, text: str, scope: str, project_dir: str) -> None:
        item = QueueItem(
            text=text,
            scope=scope,
            enqueued_at=time.time(),
            project_dir=project_dir,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(asdict(item)) + "\n")

    def depth(self) -> int:
        if not self.path.exists():
            return 0
        with self._lock:
            with open(self.path) as f:
                return sum(1 for _ in f)

    def _read_items(self) -> list[QueueItem]:
        if not self.path.exists():
            return []
        items: list[QueueItem] = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(obj, dict):
                    continue
                try:
                    items.append(
                        QueueItem(
                            text=obj["text"],
                            scope=obj["scope"],
                            enqueued_at=float(obj["enqueued_at"]),
                            project_dir=obj["project_dir"],
                            status=obj.get("status", "pending"),
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    continue
        return items

    def drain(
        self,
        handler: Callable[[QueueItem], list[Triple]],
        max_items: int | None = None,
    ) -> int:
        """Process up to max_items pending items. Returns count processed.

        handler may raise; on exception, the item is left in the queue.
        Successfully processed items are removed by rewriting the file
        with the unprocessed tail.
        """
        with self._lock:
            items = self._read_items()
            if not items:
                return 0
            limit = len(items) if max_items is None else min(max_items, len(items))
            processed = 0
            failed_indexes: list[int] = []
            for i in range(limit):
                try:
                    handler(items[i])
                    processed += 1
                except Exception:
                    failed_indexes.append(i)
            # Tail = (failed items in 0..limit) + (items at limit..end)
            tail = [items[i] for i in failed_indexes] + items[limit:]
            with open(self.path, "w") as f:
                for it in tail:
                    f.write(json.dumps(asdict(it)) + "\n")
            return processed

    def clear(self) -> None:
        with self._lock:
            if self.path.exists():
                self.path.unlink()

    # ──────────────────────────────────────────────────────────────────
    # Phase 5.8: queue compaction
    # ──────────────────────────────────────────────────────────────────

    def compact(self, retain_days: float = 7.0) -> CompactionReport:
        """Drop drained / failed markers older than `retain_days`.

        Pending items are always preserved regardless of age — they still
        need to be processed. Drained / failed markers older than the
        cutoff are dropped because we no longer need them for idempotency
        once the file rotates.

        Atomic rewrite via tempfile + os.replace — the queue file is
        never half-written even if the process crashes mid-compact.
        """
        import os
        import tempfile

        if not self.path.exists():
            return CompactionReport(
                items_before=0,
                items_after=0,
                items_dropped=0,
                bytes_before=0,
                bytes_after=0,
            )

        cutoff = time.time() - retain_days * 86400.0

        with self._lock:
            items = self._read_items()
            bytes_before = self.path.stat().st_size

            kept: list[QueueItem] = []
            for it in items:
                if it.status == "pending":
                    kept.append(it)
                elif it.enqueued_at >= cutoff:
                    kept.append(it)
                # else: drop drained / failed older than retain_days.

            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                dir=str(self.path.parent),
                prefix=".queue.compact.",
                suffix=".tmp",
                delete=False,
            )
            try:
                for it in kept:
                    tmp.write(json.dumps(asdict(it)) + "\n")
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.replace(tmp.name, self.path)
            except Exception:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass
                raise

            bytes_after = self.path.stat().st_size

        return CompactionReport(
            items_before=len(items),
            items_after=len(kept),
            items_dropped=len(items) - len(kept),
            bytes_before=bytes_before,
            bytes_after=bytes_after,
        )


@dataclass
class CompactionReport:
    """Phase 5.8 — what compact() did."""

    items_before: int
    items_after: int
    items_dropped: int
    bytes_before: int
    bytes_after: int


# ─────────────────────────────────────────────────────────────────────
# Phase 5.1b: BackgroundDrainer — periodic, bounded-concurrency drain.
# ─────────────────────────────────────────────────────────────────────


_DRAINER_LOG = logging.getLogger("calibra.drainer")


class BackgroundDrainer:
    """Periodic background drainer for the extraction queue.

    Runs in a daemon thread. Stops cleanly on shutdown via stop().
    LLM calls are bounded by a semaphore (max_concurrent) so the user's
    interactive Claude Code session is never starved.

    Idempotency model: each pending item is processed once, then its
    status flips to "drained" or "failed" and the queue file is rewritten
    with all items (drained markers preserved). On crash mid-cycle the
    in-flight items remain "pending" and are retried on next start.
    """

    def __init__(
        self,
        queue: ExtractionQueue,
        tools: CalibraTools,
        extractor: Extractor,
        poll_interval: float = 30.0,
        max_concurrent: int = 1,
        governance_enabled: bool = True,
        consolidate_interval_hours: float = 24.0,
        compact_interval_hours: float = 6.0,
        compact_retain_days: float = 7.0,
    ):
        self.queue = queue
        self.tools = tools
        self.extractor = extractor
        self.poll_interval = poll_interval
        self.max_concurrent = max_concurrent
        self.governance_enabled = governance_enabled
        # Phase 5.7 / 5.8: periodic background hygiene.
        self.consolidate_interval_hours = consolidate_interval_hours
        self.compact_interval_hours = compact_interval_hours
        self.compact_retain_days = compact_retain_days
        self._last_consolidate_at = 0.0
        self._last_compact_at = 0.0
        self._last_episode_at = 0.0
        self._episode_pending: list[tuple[float, str, str, list[str]]] = []
        self._episode_llm_summaries_used: int = 0
        self._stop_event = threading.Event()
        self._semaphore = threading.Semaphore(max_concurrent)
        self._brain_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._sleep_wake_evt = threading.Event()
        self._last_sleep_replay_at = 0.0
        self._sleep_deferred_until = 0.0
        self._last_curiosity_scan_at = 0.0

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._run_loop, name="CalibraDrainer", daemon=True)
        t.start()
        self._thread = t

    def stop(self, timeout: float = 65.0) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
        self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.drain_now(max_items=10)
            except Exception as e:  # never let the loop die
                _DRAINER_LOG.warning("drain cycle failed: %s", e)
            try:
                self._maybe_consolidate()
            except Exception as e:
                _DRAINER_LOG.warning("consolidate cycle failed: %s", e)
            try:
                self._maybe_compact()
            except Exception as e:
                _DRAINER_LOG.warning("compact cycle failed: %s", e)
            try:
                self._maybe_episode_consolidate()
            except Exception as e:
                _DRAINER_LOG.warning("episode consolidate cycle failed: %s", e)
            try:
                self._maybe_sleep_replay()
            except Exception as e:
                _DRAINER_LOG.warning("sleep replay cycle failed: %s", e)
            try:
                self._maybe_curiosity_scan()
            except Exception as e:
                _DRAINER_LOG.warning("curiosity scan failed: %s", e)
            self._stop_event.wait(self.poll_interval)

    def _maybe_consolidate(self) -> None:
        """Phase 5.7: run consolidation across both scopes if the interval is up."""
        if self.consolidate_interval_hours <= 0:
            return
        now = time.time()
        if (now - self._last_consolidate_at) < self.consolidate_interval_hours * 3600.0:
            return
        with self._brain_lock:
            try:
                self.tools.consolidate(scope="project")
                self.tools.consolidate(scope="global")
            finally:
                self._last_consolidate_at = now

    def _maybe_compact(self) -> None:
        """Phase 5.8: drop drained / failed markers older than retain_days."""
        if self.compact_interval_hours <= 0:
            return
        now = time.time()
        if (now - self._last_compact_at) < self.compact_interval_hours * 3600.0:
            return
        try:
            self.queue.compact(retain_days=self.compact_retain_days)
        finally:
            self._last_compact_at = now

    def _maybe_episode_consolidate(self) -> None:
        """Phase 5.12: batch queued observations into episodes on an interval."""
        store = getattr(self.tools, "episode_store", None)
        if store is None:
            return
        interval_min = float(os.environ.get("CALIBRA_EPISODE_INTERVAL_MIN", "30"))
        if interval_min <= 0:
            return
        now = time.time()
        if (now - self._last_episode_at) < interval_min * 60.0:
            return
        with self._brain_lock:
            pending = list(self._episode_pending)
            self._episode_pending.clear()
        self._last_episode_at = now
        if not pending:
            return
        try:
            from collections import defaultdict

            from brain.episodic.consolidator import consolidate_episodes

            by_scope: defaultdict[str, list[tuple[float, str, list[str]]]] = defaultdict(list)
            for ts, scope, text, hints in pending:
                by_scope[scope].append((ts, text, hints))
            # Optional LLM summaries: CALIBRA_EPISODE_SUMMARY_LLM + CALIBRA_EPISODE_SUMMARY_DAILY_CAP.
            summary_fn = self._episode_summary_fn_for_batch()
            for scope, obs in by_scope.items():
                consolidate_episodes(scope, obs, store, summary_fn=summary_fn)
        except Exception as e:
            _DRAINER_LOG.warning("episode consolidation failed: %s", e)

    def _episode_summary_fn_for_batch(self):
        """Return None → consolidator heuristic join.

        CALIBRA_EPISODE_SUMMARY_LLM activates future Haiku summaries; gated by
        CALIBRA_EPISODE_SUMMARY_DAILY_CAP once the summarizer is wired.
        """
        use_llm = os.environ.get("CALIBRA_EPISODE_SUMMARY_LLM", "").lower() in ("1", "true", "yes")
        if use_llm:
            cap = int(os.environ.get("CALIBRA_EPISODE_SUMMARY_DAILY_CAP", "100"))
            if getattr(self, "_episode_llm_summaries_used", 0) >= max(0, cap):
                _DRAINER_LOG.info("episode LLM summary daily cap reached (%s)", cap)
            else:
                _DRAINER_LOG.info(
                    "CALIBRA_EPISODE_SUMMARY_LLM set but extractor summarizer not wired — "
                    "using heuristic (cap %s).",
                    cap,
                )
        return None

    def _defer_heavy_load(self) -> bool:
        if os.environ.get("CALIBRA_SLEEP_SKIP_LOAD_CHECK", "").lower() in ("1", "true", "yes"):
            return False
        try:
            import psutil  # type: ignore

            if hasattr(psutil, "cpu_percent"):
                cpu = float(psutil.cpu_percent(interval=None))
                if cpu > 80.0:
                    return True
            vm = psutil.virtual_memory()
            if vm.percent > 90.0:
                return True
        except Exception:
            return False
        return False

    def _maybe_sleep_replay(self) -> None:
        if os.environ.get("CALIBRA_SLEEP_DISABLED", "").lower() in ("1", "true", "yes"):
            return
        tools = self.tools
        cq = getattr(tools, "contradiction_queue", None)
        if cq is None or getattr(tools, "episode_store", None) is None:
            return
        now = time.time()
        if now < self._sleep_deferred_until:
            return
        if self._defer_heavy_load():
            self._sleep_deferred_until = now + 300.0
            return
        from brain.sleep.idle_detector import IdleDetector

        det = IdleDetector(last_ts=lambda: float(tools.last_observation_at))
        if not det.is_idle(now=now):
            return
        cooldown = float(os.environ.get("CALIBRA_SLEEP_COOLDOWN_MIN", "2"))
        if (now - self._last_sleep_replay_at) < cooldown * 60.0:
            return
        self._sleep_wake_evt.clear()
        from brain.sleep.replay import sleep_replay_cycle

        tools.sleeping_active = True
        try:
            rep = sleep_replay_cycle(
                tools,
                scope="project",
                contradiction_queue=cq,
                cancel_event=self._sleep_wake_evt,
            )
            tools.sleep_last_report = {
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
            self._last_sleep_replay_at = time.time()
        finally:
            tools.sleeping_active = False

    def _maybe_curiosity_scan(self) -> None:
        if os.environ.get("CALIBRA_CURIOSITY_DISABLED", "").lower() in ("1", "true", "yes"):
            return
        cs = getattr(self.tools, "curiosity_store", None)
        if cs is None:
            return
        hours = float(os.environ.get("CALIBRA_CURIOSITY_SCAN_HOURS", "6"))
        if hours < 0:
            return
        now = time.time()
        if hours > 0 and (now - self._last_curiosity_scan_at) < hours * 3600.0:
            return
        from brain.curiosity.scanner import maybe_scan_curiosity

        with self._brain_lock:
            maybe_scan_curiosity(self.tools, curiosity_store=cs)
        self._last_curiosity_scan_at = now

    # ------------------------------------------------------------------
    def drain_now(self, max_items: int | None = None) -> int:
        """On-demand drain. Returns number of pending items processed."""
        with self.queue._lock:
            items = self.queue._read_items()

        pending_indices = [i for i, it in enumerate(items) if it.status == "pending"]
        if max_items is not None:
            pending_indices = pending_indices[:max_items]
        if not pending_indices:
            return 0

        outcomes: dict[int, tuple[str, list[Triple]]] = {}
        threads: list[threading.Thread] = []
        for idx in pending_indices:
            t = threading.Thread(
                target=self._extract_one,
                args=(idx, items[idx], outcomes),
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        with self._brain_lock:
            for idx in pending_indices:
                kind, triples = outcomes.get(idx, ("fail", []))
                if kind == "ok":
                    self._apply_triples(items[idx], triples)
                    items[idx].status = "drained"
                else:
                    items[idx].status = "failed"

            with self.queue._lock:
                with open(self.queue.path, "w") as f:
                    for it in items:
                        f.write(json.dumps(asdict(it)) + "\n")

        return len(pending_indices)

    # ------------------------------------------------------------------
    def _extract_one(
        self,
        idx: int,
        item: QueueItem,
        outcomes: dict[int, tuple[str, list[Triple]]],
    ) -> None:
        with self._semaphore:
            try:
                triples = self.extractor.extract(item.text)
                outcomes[idx] = ("ok", triples)
            except ExtractionError as e:
                _DRAINER_LOG.warning("permanent extraction failure: %s", e)
                outcomes[idx] = ("fail", [])
            except Exception as e:  # be defensive
                _DRAINER_LOG.warning("unexpected extraction error: %s", e)
                outcomes[idx] = ("fail", [])

    def _apply_triples(self, item: QueueItem, triples: list[Triple]) -> None:
        """Route extracted triples to the appropriate brain scope.

        Phase 5.2: when `governance_enabled`, every triple is gated by
        `apply_governance` BEFORE commit. Mode is STRICT for first-
        extraction (hint not yet in net) and PERMISSIVE for reinforcement.
        Rejected triples are logged and skipped; hedged triples have
        their confidence overwritten before commit.
        """
        from brain.mcp.persistence import Scope
        from brain.mcp.tools import _ensure_added

        scope = Scope(item.scope)
        net = self.tools.store.network(scope)
        for t in triples:
            if t.confidence < 0.6:
                continue
            hint = f"{t.subject}_{t.predicate}"

            if self.governance_enabled:
                from brain.governance import Mode, apply_governance

                mode = Mode.PERMISSIVE if hint in net.network.beliefs else Mode.STRICT
                source = t.source_text or item.text
                verdict = apply_governance(t, source, net, mode)
                if not verdict.accept:
                    _DRAINER_LOG.info(
                        "governance vetoed (%s/%s): %s",
                        verdict.filter,
                        hint,
                        verdict.reason,
                    )
                    continue
                if verdict.hedged_confidence is not None:
                    t = Triple(
                        subject=t.subject,
                        predicate=t.predicate,
                        object=t.object,
                        confidence=verdict.hedged_confidence,
                        source_text=t.source_text,
                    )

            if hint in net.network.beliefs:
                continue  # dedupe — never double-apply
            try:
                _ensure_added(net, hint, t.object)
                self.tools.store.mark_observed(scope)
            except Exception as e:
                _DRAINER_LOG.warning("apply triple failed (%s): %s", hint, e)

        hints_added = [f"{t.subject}_{t.predicate}" for t in triples if t.confidence >= 0.6]
        if hints_added and getattr(self.tools, "episode_store", None) is not None:
            dedup = list(dict.fromkeys(hints_added))
            self._episode_pending.append((float(item.enqueued_at), item.scope, item.text, dedup))
