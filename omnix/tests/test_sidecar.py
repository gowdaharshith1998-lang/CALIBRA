"""Phase 7.0 — OMNIX MVP sidecar tests.

8 tests covering the recall_and_augment sidecar and its CLI surface.

The local-only tests build a CalibraTools pinned to tmp_path so they
never read the user's real ~/.calibra brain. The subprocess CLI test
sets CALIBRA_GLOBAL_DIR + --working-dir to an empty tmp dir for the
same reason.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools
from omnix.sidecar import (
    AugmentedPrompt,
    _format_injection_block,
    recall_and_augment,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_tools(tmp_path: Path) -> CalibraTools:
    """CalibraTools pinned entirely under tmp_path (no real ~/.calibra)."""
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p" / ".calibra",
        autosave_observations=999,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "errs.log",
    )
    store = BrainStore(cfg)
    queue = ExtractionQueue(cfg.queue_path)
    return CalibraTools(store=store, queue=queue, regex_extractor=RegexExtractor())


def _seed_belief(
    tools: CalibraTools, hint: str, value, scope: str = "project", times: int = 3
) -> None:
    """Observe a hint/value enough times that confidence rises above 0.3."""
    for _ in range(times):
        tools.observe(hint=hint, value=value, scope=scope)


# ──────────────────────────────────────────────────────────────────────
# 1. basic
# ──────────────────────────────────────────────────────────────────────


def test_recall_and_augment_basic(tmp_path):
    tools = _build_tools(tmp_path)
    _seed_belief(tools, "user_lang", "python")

    result = recall_and_augment(
        prompt="what language does this project use",
        working_dir=tmp_path / "p",
        tools=tools,
    )
    assert isinstance(result, AugmentedPrompt)
    assert result.n_beliefs_injected >= 1
    assert "Known facts (from Calibra memory layer):" in result.augmented_prompt
    assert "User prompt:" in result.augmented_prompt
    assert "what language does this project use" in result.augmented_prompt
    assert any(b["belief"] == "user_lang" for b in result.recalled_beliefs)


# ──────────────────────────────────────────────────────────────────────
# 2. filters low confidence
# ──────────────────────────────────────────────────────────────────────


def test_recall_and_augment_filters_low_confidence(tmp_path):
    tools = _build_tools(tmp_path)
    _seed_belief(tools, "user_lang", "python")

    # Confidence floor above any belief's confidence => everything filtered.
    result = recall_and_augment(
        prompt="what language does this project use",
        working_dir=tmp_path / "p",
        confidence_floor=0.99,
        tools=tools,
    )
    assert result.n_beliefs_injected == 0
    assert result.augmented_prompt == result.original_prompt
    assert "Known facts" not in result.augmented_prompt


# ──────────────────────────────────────────────────────────────────────
# 3. respects max_beliefs
# ──────────────────────────────────────────────────────────────────────


def test_recall_and_augment_respects_max_beliefs(tmp_path):
    tools = _build_tools(tmp_path)
    for i in range(5):
        _seed_belief(tools, f"user_pref_{i}", f"value_{i}")

    result = recall_and_augment(
        prompt="user preferences",
        working_dir=tmp_path / "p",
        max_beliefs=2,
        tools=tools,
    )
    assert result.n_beliefs_injected <= 2


# ──────────────────────────────────────────────────────────────────────
# 4. empty brain
# ──────────────────────────────────────────────────────────────────────


def test_recall_and_augment_handles_empty_brain(tmp_path):
    tools = _build_tools(tmp_path)
    result = recall_and_augment(
        prompt="anything",
        working_dir=tmp_path / "p",
        tools=tools,
    )
    assert result.n_beliefs_injected == 0
    assert result.augmented_prompt == "anything"
    assert result.recalled_beliefs == []


# ──────────────────────────────────────────────────────────────────────
# 5. irrelevant prompt — nothing injected when filter is strict
# ──────────────────────────────────────────────────────────────────────


def test_recall_and_augment_handles_irrelevant_prompt(tmp_path):
    tools = _build_tools(tmp_path)
    _seed_belief(tools, "user_lang", "python")

    # Even if recall returns the lone belief, a strict floor drops it
    # and the original prompt comes back untouched.
    result = recall_and_augment(
        prompt="completely unrelated topic about gardening tomatoes",
        working_dir=tmp_path / "p",
        confidence_floor=0.95,
        tools=tools,
    )
    assert result.n_beliefs_injected == 0
    assert result.augmented_prompt == result.original_prompt


# ──────────────────────────────────────────────────────────────────────
# 6. CLI subprocess invocation
# ──────────────────────────────────────────────────────────────────────


def test_cli_invocation_prints_augmented_prompt(tmp_path):
    # Empty global brain + empty project brain => prints prompt verbatim.
    env = os.environ.copy()
    env["CALIBRA_GLOBAL_DIR"] = str(tmp_path / "global")
    env["CALIBRA_DRAIN_DISABLED"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omnix",
            "recall-and-augment",
            "hello world",
            "--working-dir",
            str(tmp_path / "project"),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "hello world" in proc.stdout


# ──────────────────────────────────────────────────────────────────────
# 7. uses both global and project brains
# ──────────────────────────────────────────────────────────────────────


def test_recall_and_augment_uses_both_global_and_project(tmp_path):
    tools = _build_tools(tmp_path)
    _seed_belief(tools, "project_framework", "fastapi", scope="project")
    _seed_belief(tools, "user_lang", "python", scope="global")

    result = recall_and_augment(
        prompt="what stack does this codebase use, what language",
        working_dir=tmp_path / "p",
        max_beliefs=10,
        tools=tools,
    )
    scopes = {b["scope"] for b in result.recalled_beliefs}
    assert "project" in scopes
    assert "global" in scopes


# ──────────────────────────────────────────────────────────────────────
# 8. injection block is well-formed
# ──────────────────────────────────────────────────────────────────────


def test_format_injection_block_well_formed():
    beliefs = [
        {
            "belief": "user_lang",
            "scope": "global",
            "summary": {"type": "Categorical", "top": "python"},
            "confidence": 0.82,
            "reliability": 0.91,
        },
        {
            "belief": "user_age",
            "scope": "project",
            "summary": {"type": "Belief", "mu": 30.0, "tau": 1.0},
            "confidence": 0.55,
            "reliability": 0.70,
        },
    ]
    block = _format_injection_block(beliefs, original_prompt="What is my age?")

    # Structural checks per spec format.
    assert block.startswith("Known facts (from Calibra memory layer):\n")
    assert "- user_lang: " in block
    assert "- user_age: " in block
    assert "(confidence: 0.82, reliability: 0.91)" in block
    assert "(confidence: 0.55, reliability: 0.70)" in block
    assert "\n\nUser prompt:\n" in block
    assert block.endswith("What is my age?")
