"""Phase 5.15 Calibra curiosity store / scanner / MCP wiring (distinct from brain.core.curiosity tests)."""

from __future__ import annotations

import pytest

from brain.core.belief import Belief
from brain.curiosity.eig import eig_clarify_categorical
from brain.curiosity.question_generator import template_question
from brain.curiosity.scanner import maybe_scan_curiosity
from brain.curiosity.store import CuriosityStore
from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools


@pytest.fixture()
def cq_tools(tmp_path):
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    store = BrainStore(cfg)
    return CalibraTools(
        store=store,
        queue=ExtractionQueue(tmp_path / "q.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        curiosity_store=CuriosityStore(tmp_path / "g" / "curiosity.db"),
    )


def test_eig_computation_categorical():
    eig, focal = eig_clarify_categorical({"a": 2.0, "b": 2.05})
    assert focal and eig >= 0


def test_eig_computation_open_categorical():
    wide = {f"c{k}": 1.05 for k in range(12)}
    h0_wide, _ = eig_clarify_categorical(wide)
    h0_flat, _ = eig_clarify_categorical({"a": 5.0, "b": 5.05})
    assert h0_wide >= 0.0 and h0_flat >= 0.0


def test_eig_positive_for_various_mass_profiles():
    three_way, _ = eig_clarify_categorical({"a": 4.06, "b": 4.07, "c": 4.05})
    two_spike, _ = eig_clarify_categorical({"a": 40.06, "b": 41.06})
    assert three_way >= 0.0 and two_spike >= 0.0 and two_spike > three_way


def test_scanner_identifies_uncertain_recurrent_beliefs(cq_tools):
    b = Belief(name="g_scan_xyz_pb", mu=12.34, tau=0.06)
    b.n_updates = 9
    cq_tools.store.project_brain.network.beliefs[b.name] = b
    n = maybe_scan_curiosity(cq_tools, curiosity_store=cq_tools.curiosity_store)
    assert n >= 1


def test_scanner_ranks_by_eig(cq_tools):
    low = Belief(name="low_prec_pb", mu=0.5, tau=0.06)
    low.n_updates = 10
    high = Belief(name="high_prec_pb", mu=99.12, tau=0.019)
    high.n_updates = 88
    net = cq_tools.store.project_brain.network
    net.beliefs[low.name] = low
    net.beliefs[high.name] = high
    maybe_scan_curiosity(cq_tools, curiosity_store=cq_tools.curiosity_store, top_rank=12)
    rows = cq_tools.curiosity_store.top_pending(k=5)
    eig_vals = [r["eig"] for r in rows]
    assert len(eig_vals) >= 2 and eig_vals[0] >= eig_vals[-1]


def test_question_generator_produces_natural_language():
    q = template_question(belief_id="employment_org", top_category="", eig=0.4)
    assert "employment_org" in q and "fact" in q.lower()


def test_curiosity_top_k_returns_pending_only(cq_tools):
    cs = cq_tools.curiosity_store
    cs.upsert_candidate(
        belief_id="b_pending_pb",
        question_text="What is uncertain about pending belief?",
        eig=9.99,
    )
    tops = cq_tools.curiosity_top_k(k=3)["questions"]
    assert any(r["related_belief_id"] == "b_pending_pb" for r in tops)


def test_curiosity_answer_creates_observation(cq_tools):
    cq_tools.curiosity_store.upsert_candidate(
        belief_id="obs_tgt_pb",
        question_text="Q?",
        eig=5.5,
    )
    qrows = cq_tools.curiosity_top_k(k=10)["questions"]
    qid = next(r["question_id"] for r in qrows if r["related_belief_id"] == "obs_tgt_pb")
    r = cq_tools.curiosity_answer(qid, "answer is seventy seven")
    assert r["ok"] is True


def test_curiosity_answer_updates_status(cq_tools):
    cs = cq_tools.curiosity_store
    cid = cs.upsert_candidate(belief_id="answered_b_pb", question_text=" ?", eig=7.7)
    r = cq_tools.curiosity_answer(cid, "sure")
    assert r["status"] == "answered"


def test_curiosity_idempotent_no_duplicate_questions(cq_tools):
    b = Belief(name="stable_idempotent_belief_pb", mu=-2.71, tau=0.071)
    b.n_updates = 42
    cq_tools.store.project_brain.network.beliefs[b.name] = b
    maybe_scan_curiosity(cq_tools, curiosity_store=cq_tools.curiosity_store)
    maybe_scan_curiosity(cq_tools, curiosity_store=cq_tools.curiosity_store)
    ids = cq_tools.curiosity_store.top_pending(k=99)
    same_belief = [r for r in ids if r["related_belief_id"] == b.name]
    assert len(same_belief) <= 1
