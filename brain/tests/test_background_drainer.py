"""Phase 5.1b — BackgroundDrainer unit tests.

Use MockExtractor (or a tiny ad-hoc extractor) — no real subprocess calls.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from brain.extraction.base import ExtractionError, Extractor, Triple
from brain.extraction.mock import MockExtractor
from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import BackgroundDrainer, ExtractionQueue, QueueItem
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools


def _build(tmp_path: Path) -> tuple[CalibraTools, ExtractionQueue]:
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    queue = ExtractionQueue(cfg.queue_path)
    tools = CalibraTools(
        store=BrainStore(cfg),
        queue=queue,
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
    )
    return tools, queue


def _enqueue(queue: ExtractionQueue, text: str, scope: str = "global") -> None:
    queue.enqueue(text=text, scope=scope, project_dir="/tmp/test")


def _triple(s: str, p: str, o: str, c: float = 0.9) -> Triple:
    return Triple(subject=s, predicate=p, object=o, confidence=c)


# ---------------------------------------------------------------------


def test_drain_now_processes_pending_items(tmp_path):
    tools, queue = _build(tmp_path)
    for n in range(3):
        _enqueue(queue, f"text-{n}")

    extractor = MockExtractor([_triple("u", "likes", "music")])

    # Make per-call extractor: returns one unique Triple per item so dedupe doesn't drop
    class PerCall(Extractor):
        def __init__(self):
            self.n = 0

        def extract(self, text):
            self.n += 1
            return [_triple("user", f"prop_{self.n}", f"val_{self.n}")]

    drainer = BackgroundDrainer(
        queue=queue, tools=tools, extractor=PerCall(), governance_enabled=False
    )
    n = drainer.drain_now()

    assert n == 3
    items = queue._read_items()
    assert len(items) == 3
    assert all(it.status == "drained" for it in items)
    assert len(tools.store.global_brain.network.beliefs) == 3


def test_drain_now_skips_already_drained_items(tmp_path):
    tools, queue = _build(tmp_path)
    # Pre-write 1 drained + 2 pending directly
    queue.path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue.path, "w") as f:
        f.write(
            json.dumps(
                {
                    "text": "old",
                    "scope": "global",
                    "enqueued_at": time.time(),
                    "project_dir": "/x",
                    "status": "drained",
                }
            )
            + "\n"
        )
    _enqueue(queue, "new-1")
    _enqueue(queue, "new-2")

    class CountingExtractor(Extractor):
        def __init__(self):
            self.calls = 0

        def extract(self, text):
            self.calls += 1
            return [_triple("user", f"p{self.calls}", "v")]

    ex = CountingExtractor()
    drainer = BackgroundDrainer(queue=queue, tools=tools, extractor=ex, governance_enabled=False)
    n = drainer.drain_now()

    assert n == 2
    assert ex.calls == 2
    items = queue._read_items()
    assert len(items) == 3  # all preserved
    assert sum(1 for it in items if it.status == "drained") == 3


def test_drain_now_marks_failed_items_after_retries(tmp_path):
    tools, queue = _build(tmp_path)
    _enqueue(queue, "bad")

    class AlwaysFail(Extractor):
        def extract(self, text):
            raise ExtractionError("simulated permanent failure")

    drainer = BackgroundDrainer(
        queue=queue, tools=tools, extractor=AlwaysFail(), governance_enabled=False
    )
    n = drainer.drain_now()

    assert n == 1
    items = queue._read_items()
    assert len(items) == 1
    assert items[0].status == "failed"

    # Subsequent drain does NOT reprocess the failed item
    again = drainer.drain_now()
    assert again == 0


def test_background_thread_starts_and_stops(tmp_path):
    tools, queue = _build(tmp_path)
    drainer = BackgroundDrainer(
        queue=queue,
        tools=tools,
        extractor=MockExtractor(),
        poll_interval=0.05,
        governance_enabled=False,
    )

    drainer.start()
    time.sleep(0.15)
    assert drainer._thread is not None
    assert drainer._thread.is_alive()

    drainer.stop(timeout=2.0)
    assert drainer._thread is None or not drainer._thread.is_alive()


def test_concurrent_extractions_respect_semaphore(tmp_path):
    tools, queue = _build(tmp_path)
    for n in range(5):
        _enqueue(queue, f"text-{n}")

    state = {"in_flight": 0, "max_in_flight": 0}
    state_lock = threading.Lock()

    class SlowExtractor(Extractor):
        def __init__(self):
            self.idx = 0
            self.idx_lock = threading.Lock()

        def extract(self, text):
            with self.idx_lock:
                self.idx += 1
                my_idx = self.idx
            with state_lock:
                state["in_flight"] += 1
                state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
            time.sleep(0.3)
            with state_lock:
                state["in_flight"] -= 1
            return [_triple("user", f"p{my_idx}", f"v{my_idx}")]

    drainer = BackgroundDrainer(
        queue=queue,
        tools=tools,
        extractor=SlowExtractor(),
        max_concurrent=2,
        governance_enabled=False,
    )
    n = drainer.drain_now()

    assert n == 5
    assert state["max_in_flight"] <= 2, f"semaphore breach: max_in_flight={state['max_in_flight']}"
    assert state["max_in_flight"] >= 2, "expected at least 2 concurrent"


def test_idempotent_under_simulated_crash(tmp_path):
    tools, queue = _build(tmp_path)
    _enqueue(queue, "good-1")

    # Append a corrupt half-line to simulate mid-write crash.
    queue.path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue.path, "a") as f:
        f.write('{"text": "broken", "scope": "global"\n')  # no closing brace = invalid json

    _enqueue(queue, "good-2")

    class PerCall(Extractor):
        def __init__(self):
            self.n = 0

        def extract(self, text):
            self.n += 1
            return [_triple("user", f"p{self.n}", "v")]

    drainer = BackgroundDrainer(
        queue=queue, tools=tools, extractor=PerCall(), governance_enabled=False
    )
    n = drainer.drain_now()

    # Two valid items processed; corrupt line silently skipped.
    assert n == 2
    items = queue._read_items()
    texts = [it.text for it in items]
    assert "good-1" in texts
    assert "good-2" in texts
    assert all(it.status == "drained" for it in items)


def test_drainer_episode_buffer_flushes_when_interval_elapsed(tmp_path, monkeypatch):
    from brain.episodic.episode import EpisodeStore

    monkeypatch.setenv("CALIBRA_EPISODE_INTERVAL_MIN", "0.001")

    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    queue = ExtractionQueue(cfg.queue_path)
    ep_store = EpisodeStore(tmp_path / "eps.db")
    tools = CalibraTools(
        store=BrainStore(cfg),
        queue=queue,
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=ep_store,
    )

    for n in range(3):
        queue.enqueue(text=f"obs-{n}", scope="project", project_dir=str(tmp_path))

    class PerCall(Extractor):
        def __init__(self) -> None:
            self.n = 0

        def extract(self, text):
            self.n += 1
            return [_triple("user", f"p_{self.n}", f"v_{self.n}")]

    drainer = BackgroundDrainer(
        queue=queue,
        tools=tools,
        extractor=PerCall(),
        governance_enabled=False,
    )
    drainer.drain_now()
    assert len(drainer._episode_pending) == 3

    drainer._last_episode_at = 0.0
    drainer._maybe_episode_consolidate()

    eps = ep_store.list_since("project", since=0)
    assert len(eps) >= 1
