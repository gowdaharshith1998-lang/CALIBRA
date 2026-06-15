"""Phase 6.0 — MCP server lifecycle and registration tests.

These don't spin up a real stdio transport — they verify the FastMCP app
is built with all expected tools, that build_tools() wires the brain
correctly, and that hooks/extraction-queue plumbing is sound.
"""

import os
from pathlib import Path

import pytest

from brain.extraction.regex import RegexExtractor
from brain.mcp import hooks as hookmod
from brain.mcp.config import CalibraConfig, default_config
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools, make_default_tools


def _cfg(tmp_path: Path) -> CalibraConfig:
    return CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )


def test_default_config_honours_mcp_project_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_PROJECT_DIR", str(tmp_path / "myproject"))
    cfg = default_config()
    assert cfg.project_dir == (tmp_path / "myproject" / ".calibra")


def test_default_config_falls_back_to_cwd(tmp_path, monkeypatch):
    monkeypatch.delenv("MCP_PROJECT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = default_config()
    assert cfg.project_dir == (tmp_path / ".calibra")


def test_make_default_tools_returns_wired_calibra_tools(tmp_path):
    cfg = _cfg(tmp_path)
    tools = make_default_tools(BrainStore(cfg), ExtractionQueue(cfg.queue_path))
    assert isinstance(tools, CalibraTools)
    assert isinstance(tools.regex_extractor, RegexExtractor)
    assert tools.llm_extractor is None


def test_build_server_registers_all_eight_tools(tmp_path, monkeypatch):
    pytest.importorskip(
        "mcp", reason="MCP runtime is optional; install 'mcp' package to enable this test"
    )
    monkeypatch.setenv("CALIBRA_GLOBAL_DIR", str(tmp_path / "g"))
    monkeypatch.setenv("MCP_PROJECT_DIR", str(tmp_path / "proj"))
    # Phase 5.1b: don't spawn a real `claude -p` drainer during tests.
    monkeypatch.setenv("CALIBRA_DRAIN_DISABLED", "1")
    from brain.mcp.server import build_server

    app, tools = build_server()
    expected = {
        "observe",
        "observe_text",
        "observe_global",
        "query",
        "recall",
        "status",
        "list_beliefs",
        "forget",
    }
    # FastMCP exposes its tool registry via _tool_manager
    registered = set(app._tool_manager._tools.keys())
    assert expected.issubset(registered), f"missing: {expected - registered}"
    # Phase 5.1b: drain_queue exposed for on-demand draining
    assert "drain_queue" in registered


def test_post_turn_hook_runs_observe_text(tmp_path):
    cfg = _cfg(tmp_path)
    tools = make_default_tools(BrainStore(cfg), ExtractionQueue(cfg.queue_path))
    res = hookmod.post_turn(tools, user_text="My name is Alice.")
    assert res.error is None
    assert res.queue_depth == 1


def test_post_turn_hook_with_empty_text_is_noop(tmp_path):
    cfg = _cfg(tmp_path)
    tools = make_default_tools(BrainStore(cfg), ExtractionQueue(cfg.queue_path))
    res = hookmod.post_turn(tools, user_text="   ")
    assert res.accepted_count == 0
    assert res.queue_depth == 0
