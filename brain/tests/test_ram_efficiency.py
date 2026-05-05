"""Phase 5.9 — RAM efficiency: lazy encoder, slots, drain concurrency, scopes, fp16."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from brain.core.belief import Belief
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
from brain.extraction.base import Triple
from brain.extraction.base import Extractor
from brain.llm.belief_retrieval import BeliefRetriever
from brain.mcp.config import CalibraConfig, max_drain_concurrency
from brain.mcp.extraction_queue import BackgroundDrainer, ExtractionQueue
from brain.mcp.persistence import BrainStore, Scope
from brain.mcp.tools import CalibraTools


def test_retrieval_lazy_loads_embedding_model():
    net = HierarchicalNetwork()
    net.add_memory(Belief(name="x", mu=1.0))
    r = BeliefRetriever(net, descriptions={"x": "test belief x"})
    assert r._encoder is None
    r.find("hello", top_k=1)
    assert r._encoder is not None


def test_belief_uses_slots():
    b = Belief(name="n", mu=1.0)
    assert hasattr(Belief, "__slots__")
    assert not hasattr(b, "__dict__")


def test_categorical_belief_uses_slots():
    c = CategoricalBelief(name="c", alphas={"a": 1.0})
    assert hasattr(CategoricalBelief, "__slots__")
    assert not hasattr(c, "__dict__")


def test_open_categorical_belief_uses_slots():
    o = OpenCategoricalBelief(name="o")
    assert hasattr(OpenCategoricalBelief, "__slots__")
    assert not hasattr(o, "__dict__")


def test_triple_uses_slots():
    t = Triple("s", "p", "o", 0.9)
    assert hasattr(Triple, "__slots__")
    assert not hasattr(t, "__dict__")


def test_drain_concurrency_respects_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv("CALIBRA_MAX_DRAIN_CONCURRENCY", "1")
    assert max_drain_concurrency(default=99) == 1

    active = {"n": 0, "peak": 0}
    lock = threading.Lock()

    class PeakExtractor(Extractor):
        def extract(self, text: str) -> list[Triple]:
            with lock:
                active["n"] += 1
                active["peak"] = max(active["peak"], active["n"])
            time.sleep(0.04)
            with lock:
                active["n"] -= 1
            return [Triple("a", "b", "o", 0.9)]

    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=999,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "e.log",
    )
    for d in (cfg.global_dir, cfg.project_dir):
        d.mkdir(parents=True, exist_ok=True)
    store = BrainStore(cfg)
    queue = ExtractionQueue(tmp_path / "q.jsonl")
    from brain.extraction.regex import RegexExtractor

    tools = CalibraTools(
        store=store,
        queue=queue,
        regex_extractor=RegexExtractor(),
        llm_extractor=PeakExtractor(),
    )
    drainer = BackgroundDrainer(
        queue=queue,
        tools=tools,
        extractor=PeakExtractor(),
        poll_interval=999.0,
        max_concurrent=1,
        governance_enabled=False,
        consolidate_interval_hours=0,
        compact_interval_hours=0,
    )
    for i in range(5):
        queue.enqueue(f"t{i}", scope="project", project_dir=str(tmp_path))
    drainer.drain_now()
    assert active["peak"] == 1


def test_lazy_load_scope_global_not_loaded_when_only_project(tmp_path):
    from brain.memory.persistence import save_hierarchy

    ppath = tmp_path / "project.json"
    save_hierarchy(HierarchicalNetwork(), ppath)

    loads: list[Path] = []

    def tracking(p: Path, log: Path, scope: str) -> HierarchicalNetwork:
        loads.append(p)
        return HierarchicalNetwork()

    cfg = CalibraConfig(
        global_dir=tmp_path,
        project_dir=tmp_path,
        load_error_log=tmp_path / "err.log",
    )
    with patch("brain.mcp.persistence._load_or_empty", side_effect=tracking):
        store = BrainStore(cfg)
        _ = store.project_brain
    assert len(loads) == 1
    assert loads[0] == cfg.project_brain_path


def test_embedding_cache_stored_float16():
    net = HierarchicalNetwork()
    net.add_memory(Belief(name="a", mu=1.0))
    r = BeliefRetriever(net, descriptions={"a": "alpha"})
    r._build_index()
    assert r._embeddings is not None
    assert r._embeddings.dtype == np.float16
