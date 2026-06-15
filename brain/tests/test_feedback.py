"""Phase 5.5 — explicit user feedback tool tests (8 cases).

Names match docs/specs/PHASES_5_2_5_5_5_7_5_8_6_3_7_0_SPEC.md exactly.
"""

from pathlib import Path

import pytest

from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools


def _build(tmp_path: Path) -> CalibraTools:
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=999,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "errs.log",
    )
    store = BrainStore(cfg)
    queue = ExtractionQueue(cfg.queue_path)
    return CalibraTools(store=store, queue=queue, regex_extractor=RegexExtractor())


def test_feedback_confirm_increments_n_confirmed(tmp_path):
    t = _build(tmp_path)
    t.observe("user_likes", "python")
    out = t.feedback("user_likes", kind="confirm")
    assert out["ok"]
    assert out["n_confirmed"] == 1
    assert out["n_contradicted"] == 0


def test_feedback_contradict_increments_n_contradicted(tmp_path):
    t = _build(tmp_path)
    t.observe("user_likes", "python")
    out = t.feedback("user_likes", kind="contradict")
    assert out["ok"]
    assert out["n_confirmed"] == 0
    assert out["n_contradicted"] == 1


def test_feedback_unknown_belief_returns_ok_false(tmp_path):
    t = _build(tmp_path)
    out = t.feedback("nonexistent", kind="confirm")
    assert out["ok"] is False
    assert "error" in out


def test_feedback_unknown_kind_raises(tmp_path):
    t = _build(tmp_path)
    t.observe("user_likes", "python")
    with pytest.raises(ValueError):
        t.feedback("user_likes", kind="approve")


def test_feedback_weight_applies_correctly(tmp_path):
    t = _build(tmp_path)
    t.observe("user_likes", "python")
    out = t.feedback("user_likes", kind="confirm", weight=3.0)
    assert out["n_confirmed"] == 3


def test_feedback_persists_across_save_load(tmp_path):
    t = _build(tmp_path)
    t.observe("user_likes", "python")
    t.feedback("user_likes", kind="confirm", weight=2.0)
    # Force save and reload from disk.
    t.store._save_project()

    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=999,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "errs.log",
    )
    store2 = BrainStore(cfg)
    b = store2.project_brain.network.beliefs["user_likes"]
    assert b.n_confirmed == 2


def test_feedback_reliability_climbs_after_repeated_confirms(tmp_path):
    t = _build(tmp_path)
    t.observe("user_likes", "python")
    b = t.store.project_brain.network.beliefs["user_likes"]
    r0 = b.reliability()
    for _ in range(10):
        t.feedback("user_likes", kind="confirm")
    assert b.reliability() > r0
    # Laplace formula: (10+1)/(10+0+2) = 11/12 ≈ 0.917
    assert b.reliability() > 0.9


def test_feedback_mcp_tool_registered(tmp_path, monkeypatch):
    pytest.importorskip(
        "mcp", reason="MCP runtime is optional; install 'mcp' package to enable this test"
    )
    monkeypatch.setenv("CALIBRA_DRAIN_DISABLED", "1")
    from brain.mcp.server import build_server

    app, _tools = build_server()
    # FastMCP exposes registered tools via list_tools (async) or _tool_manager.
    names = set(app._tool_manager._tools.keys())
    assert "feedback" in names
