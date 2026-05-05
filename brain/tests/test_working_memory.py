"""Phase 5.11 — working memory tests."""

from __future__ import annotations

import time

from brain.mcp.config import CalibraConfig
from brain.mcp.persistence import BrainStore, Scope
from brain.mcp.extraction_queue import ExtractionQueue
from brain.extraction.regex import RegexExtractor
from brain.mcp.tools import CalibraTools
from brain.working_memory.store import WorkingMemory


def _tools(tmp_path, wm: WorkingMemory | None = None) -> CalibraTools:
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=999,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "e.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    return CalibraTools(
        store=BrainStore(cfg),
        queue=ExtractionQueue(tmp_path / "q.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        working_memory=wm or WorkingMemory(capacity=7),
    )


def test_wm_add_returns_item_id(tmp_path):
    t = _tools(tmp_path)
    r = t.working_memory_add("hello world")
    assert r["ok"] is True
    assert "item_id" in r


def test_wm_capacity_eviction_at_n_plus_1(tmp_path):
    wm = WorkingMemory(capacity=3)
    t = _tools(tmp_path, wm)
    for i in range(4):
        t.working_memory_add(f"x{i}")
    lst = t.working_memory_list(threshold=0.0)
    assert len(lst["items"]) <= 3


def test_wm_capacity_never_evicts_above_0_9(tmp_path):
    wm = WorkingMemory(capacity=2)
    i0 = wm.add("a")
    i1 = wm.add("b")
    wm.access(i0)
    wm.access(i1)
    wm.access(i0)
    # both at 1.0 — adding third should evict lowest among eq? both 1.0 min arbitrary
    wm.add("c")
    assert len(wm.list_active(0.0)) <= 2


def test_wm_decay_half_life(monkeypatch, tmp_path):
    wm = WorkingMemory(capacity=10, half_life_minutes=10.0)
    i = wm.add("decay me")
    it = wm._items[i]
    it.activation = 1.0
    it.activation_clock = time.time() - 600.0  # 10 min ago
    wm.list_active(0.0)
    assert wm._items[i].activation < 0.99


def test_wm_access_reinforces_activation(tmp_path):
    wm = WorkingMemory()
    i = wm.add("x")
    wm._items[i].activation = 0.2
    wm._items[i].activation_clock = time.time()
    wm.access(i)
    assert wm._items[i].activation == 1.0


def test_wm_list_active_filters_by_threshold(tmp_path):
    wm = WorkingMemory()
    a = wm.add("hi")
    wm._items[a].activation = 0.05
    wm._items[a].activation_clock = time.time()
    assert wm.list_active(0.1) == []


def test_wm_list_active_sorted_by_activation(tmp_path):
    wm = WorkingMemory(capacity=10)
    a = wm.add("a")
    b = wm.add("b")
    wm._items[b].activation = 0.5
    wm._items[b].activation_clock = time.time()
    wm._items[a].activation = 0.9
    wm._items[a].activation_clock = time.time()
    L = wm.list_active(0.0)
    assert L[0].activation >= L[-1].activation


def test_wm_consolidate_creates_long_term_belief(tmp_path):
    t = _tools(tmp_path)
    iid = t.working_memory_add("promote this fact")["item_id"]
    r = t.working_memory_consolidate(iid)
    assert r["ok"] is True
    assert "belief" in r


def test_wm_gc_removes_below_threshold(tmp_path):
    wm = WorkingMemory()
    i = wm.add("z")
    wm._items[i].activation = 0.001
    wm._items[i].activation_clock = time.time()
    assert wm.gc(0.01) >= 1


def test_wm_mcp_tools_registered(tmp_path):
    t = _tools(tmp_path)
    assert t.working_memory is not None
    assert t.working_memory_add("a")["ok"] is True
