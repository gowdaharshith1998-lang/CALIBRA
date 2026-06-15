"""Phase 6.0c — agent library parser, ingestion, and recall_agent tests."""

from pathlib import Path

import pytest

from brain.extraction.regex import RegexExtractor
from brain.mcp.agent_library import (
    discover_agent_files,
    ingest_agent_library,
    parse_agent_file,
    recall_agent,
)
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools

_REPO_ROOT = Path(__file__).resolve().parents[2]
_AGENTS_ROOT = _REPO_ROOT / ".claude" / "agents"


def _build_tools(tmp_path: Path) -> CalibraTools:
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


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    """One-time fixture: parse + ingest the entire agent library.

    Module-scoped because re-ingesting 98 agents per test would be slow.
    """
    tmp_path = tmp_path_factory.mktemp("ingest")
    tools = _build_tools(tmp_path)
    report = ingest_agent_library(tools, _AGENTS_ROOT)
    return tools, report


def test_agent_library_parses_all_98_files():
    files = discover_agent_files(_AGENTS_ROOT)
    assert len(files) == 98
    parsed_ok = 0
    for f in files:
        info = parse_agent_file(f, _AGENTS_ROOT)
        if info is not None and info.name and info.description:
            parsed_ok += 1
    # Allow up to 3 files to lack a description (templates, etc.).
    assert parsed_ok >= 95, f"only {parsed_ok}/98 parsed cleanly"


def test_ingestion_writes_to_global_scope(ingested):
    tools, report = ingested
    assert report["parsed"] >= 95
    assert report["failed"] <= 3
    # Global brain should have at least 200 beliefs (98 × ~3 each)
    assert len(tools.store.global_brain.network.beliefs) >= 200
    assert len(tools.store.project_brain.network.beliefs) == 0


def test_recall_agent_returns_specialists(ingested):
    tools, _ = ingested
    out = recall_agent(tools, "write unit tests for python code", limit=5)
    agents = [a["agent"] for a in out["agents"]]
    # At least one of the canonical testing agents should surface.
    testing_agents = {"tester", "tdd-london-swarm", "production-validator"}
    assert any(a in testing_agents for a in agents), (
        f"expected a testing agent in top 5, got {agents}"
    )


def test_recall_agent_returns_architects(ingested):
    tools, _ = ingested
    out = recall_agent(tools, "design the system architecture", limit=5)
    agents = [a["agent"] for a in out["agents"]]
    arch_agents = {"system-architect", "architecture", "repo-architect", "adr-architect"}
    assert any(a in arch_agents for a in agents), (
        f"expected an architecture agent in top 5, got {agents}"
    )


def test_recall_agent_returns_security(ingested):
    tools, _ = ingested
    out = recall_agent(tools, "audit code for security vulnerabilities", limit=5)
    agents = [a["agent"] for a in out["agents"]]
    sec_agents = {
        "security-architect",
        "security-auditor",
        "security-manager",
        "security-architect-aidefence",
        "aidefence-guardian",
    }
    assert any(a in sec_agents for a in agents), f"expected a security agent in top 5, got {agents}"


def test_recall_agent_handles_no_match_gracefully(ingested):
    tools, _ = ingested
    out = recall_agent(tools, "xyzzyplugh foobarbaz", limit=5)
    # Should not crash; may return some best-effort matches with low scores.
    assert "agents" in out
    assert isinstance(out["agents"], list)


def test_recall_agent_includes_metadata(ingested):
    tools, _ = ingested
    out = recall_agent(tools, "implement a new feature", limit=5)
    assert out["agents"], "expected at least one agent"
    sample = out["agents"][0]
    # Each entry should carry the metadata fields.
    for k in ("agent", "score", "specialty", "category", "related"):
        assert k in sample


def test_re_ingestion_is_idempotent(tmp_path):
    tools = _build_tools(tmp_path)
    r1 = ingest_agent_library(tools, _AGENTS_ROOT)
    n1 = len(tools.store.global_brain.network.beliefs)
    r2 = ingest_agent_library(tools, _AGENTS_ROOT)
    n2 = len(tools.store.global_brain.network.beliefs)
    # Belief count may grow slightly (CategoricalBelief alphas accumulate)
    # but the *set of belief names* should be exactly the same.
    assert n2 == n1, f"second ingest changed belief count from {n1} to {n2}"
