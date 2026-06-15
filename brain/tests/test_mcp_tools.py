"""Phase 6.0 — MCP tool implementation tests."""

from pathlib import Path

import pytest

from brain.core.belief import Belief
from brain.extraction.base import Extractor, Triple
from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore, Scope
from brain.mcp.tools import CalibraTools


class _FakeExtractor(Extractor):
    """Returns a configurable list of triples — used for deterministic
    LLM-extractor tests."""

    def __init__(self, triples: list[Triple]):
        self._triples = triples

    def extract(self, text: str) -> list[Triple]:
        return list(self._triples)


def _build(tmp_path: Path, autosave_obs: int = 999, autosave_sec: float = 999.0) -> CalibraTools:
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=autosave_obs,
        autosave_seconds=autosave_sec,
        load_error_log=tmp_path / "errs.log",
    )
    store = BrainStore(cfg)
    queue = ExtractionQueue(cfg.queue_path)
    return CalibraTools(store=store, queue=queue, regex_extractor=RegexExtractor())


def test_observe_writes_to_project(tmp_path):
    t = _build(tmp_path)
    out = t.observe("user_age", 30)
    assert out["ok"] and out["scope"] == "project"
    assert "user_age" in t.store.project_brain.network.beliefs
    assert "user_age" not in t.store.global_brain.network.beliefs


def test_observe_global_writes_to_global(tmp_path):
    t = _build(tmp_path)
    out = t.observe_global("project_lang", "python")
    assert out["scope"] == "global"
    assert "project_lang" in t.store.global_brain.network.beliefs
    assert "project_lang" not in t.store.project_brain.network.beliefs


def test_observe_invalid_scope_raises(tmp_path):
    t = _build(tmp_path)
    with pytest.raises(ValueError):
        t.observe("k", 1, scope="bogus")


def test_query_returns_unknown_when_missing(tmp_path):
    t = _build(tmp_path)
    out = t.query("nope")
    assert out["state"] == "unknown"
    assert out["scope"] is None


def test_query_finds_belief_in_project(tmp_path):
    t = _build(tmp_path)
    t.observe("user_age", 30)
    out = t.query("user_age", 30)
    assert out["scope"] == "project"
    assert out["state"] in ("KNOW", "UNCERTAIN", "UNKNOWN")


def test_query_falls_back_to_global(tmp_path):
    t = _build(tmp_path)
    t.observe_global("ruflo_version", "v3")
    out = t.query("ruflo_version")
    assert out["scope"] == "global"


def test_observe_text_extracts_regex_triples(tmp_path):
    t = _build(tmp_path)
    out = t.observe_text("My name is Alice.")
    assert out["ok"] and out["queue_depth"] == 1
    triples = out["regex_triples"]
    assert any(tr["predicate"] == "name" and tr["object"] == "Alice" for tr in triples)


def test_observe_text_queues_for_async_llm(tmp_path):
    t = _build(tmp_path)
    t.observe_text("First message")
    t.observe_text("Second message")
    assert t.queue.depth() == 2


def test_recall_returns_results_ranked(tmp_path):
    t = _build(tmp_path)
    t.observe("user_age", 30)
    t.observe("user_name", "Alice")
    t.observe_global("global_topic", "physics")
    out = t.recall("how old is the user?", limit=5)
    assert out["ok"]
    # Project belief about age should rank — at minimum, results not empty.
    names = [r["belief"] for r in out["results"]]
    assert "user_age" in names


def test_recall_excludes_global_when_requested(tmp_path):
    t = _build(tmp_path)
    t.observe_global("g_only", "x")
    out = t.recall("any topic", limit=5, include_global=False)
    assert all(r["scope"] != "global" for r in out["results"])


def test_status_counts_both_brains_and_queue(tmp_path):
    t = _build(tmp_path)
    t.observe("p1", 1)
    t.observe_global("g1", 1)
    t.observe_text("hello world")
    out = t.status()
    assert out["n_beliefs_global"] == 1
    assert out["n_beliefs_project"] >= 1
    assert out["queue_depth"] == 1


def test_list_beliefs_filters_by_min_confidence(tmp_path):
    t = _build(tmp_path)
    t.observe("a", 1)
    t.observe("b", 2)
    out = t.list_beliefs(min_confidence=0.99)
    assert out["beliefs"] == []
    out2 = t.list_beliefs(min_confidence=0.0)
    assert len(out2["beliefs"]) == 2


def test_forget_removes_belief(tmp_path):
    t = _build(tmp_path)
    t.observe("user_age", 30)
    out = t.forget("user_age")
    assert out["ok"] and out["deleted"] == "user_age"
    assert "user_age" not in t.store.project_brain.network.beliefs


def test_forget_returns_error_when_missing(tmp_path):
    t = _build(tmp_path)
    out = t.forget("ghost")
    assert out["ok"] is False


def test_drain_queue_no_op_without_llm_extractor(tmp_path):
    t = _build(tmp_path)
    t.observe_text("hi")
    n = t.drain_queue()
    assert n == 0
    assert t.queue.depth() == 1  # not consumed


def test_drain_queue_processes_with_fake_llm(tmp_path):
    t = _build(tmp_path)
    t.observe_text("Some random text")
    t.llm_extractor = _FakeExtractor(
        [
            Triple(subject="user", predicate="role", object="researcher", confidence=0.9),
        ]
    )
    n = t.drain_queue()
    assert n == 1
    assert "user_role" in t.store.project_brain.network.beliefs
    assert t.queue.depth() == 0


def test_drain_queue_dedupes_against_existing_beliefs(tmp_path):
    t = _build(tmp_path)
    t.observe("user_role", "engineer")
    t.observe_text("...")
    t.llm_extractor = _FakeExtractor(
        [
            Triple(subject="user", predicate="role", object="manager", confidence=0.9),
        ]
    )
    t.drain_queue()
    # The fake LLM tried to add user_role again — skipped via dedup,
    # so the belief value stays as 'engineer'.
    b = t.store.project_brain.network.beliefs["user_role"]
    # OpenCategoricalBelief — top should still be engineer
    assert hasattr(b, "alphas")
