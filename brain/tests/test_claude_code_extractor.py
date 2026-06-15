"""Phase 5.1b — ClaudeCodeExtractor unit tests.

All `subprocess.run` calls are mocked. No real `claude -p` invocations.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from brain.extraction.base import ExtractionError, Triple
from brain.extraction.llm_adapters import ClaudeCodeExtractor


def _ok(stdout: str) -> MagicMock:
    m = MagicMock()
    m.returncode = 0
    m.stdout = stdout
    m.stderr = ""
    return m


def _build(runner, tmp_path: Path, **kw) -> ClaudeCodeExtractor:
    return ClaudeCodeExtractor(
        runner=runner,
        error_log_path=tmp_path / "extraction_errors.log",
        **kw,
    )


def test_extract_parses_valid_jsonlines(tmp_path):
    stdout = "\n".join(
        [
            json.dumps({"subject": "Hg", "predicate": "is_a", "object": "user", "confidence": 0.9}),
            json.dumps(
                {
                    "subject": "Hg",
                    "predicate": "based_in",
                    "object": "Orange County",
                    "confidence": 0.85,
                }
            ),
        ]
    )
    runner = MagicMock(return_value=_ok(stdout))
    ex = _build(runner, tmp_path)

    triples = ex.extract("I'm Hg, based in Orange County")

    assert len(triples) == 2
    assert triples[0].subject == "Hg"
    assert triples[0].predicate == "is_a"
    assert triples[0].object == "user"
    assert triples[0].confidence == pytest.approx(0.9)
    assert triples[1].predicate == "based_in"
    assert triples[1].object == "Orange County"
    runner.assert_called_once()


def test_extract_skips_malformed_lines(tmp_path):
    stdout = "\n".join(
        [
            json.dumps({"subject": "Hg", "predicate": "is_a", "object": "user", "confidence": 0.9}),
            "not json at all {",
            "",
            json.dumps({"subject": "Hg"}),  # missing keys
        ]
    )
    runner = MagicMock(return_value=_ok(stdout))
    log = tmp_path / "extraction_errors.log"
    ex = _build(runner, tmp_path)

    triples = ex.extract("text")

    assert len(triples) == 1
    assert triples[0].subject == "Hg"
    assert log.exists()
    contents = log.read_text()
    assert "non-json line" in contents or "missing keys" in contents


def test_extract_handles_empty_response(tmp_path):
    runner = MagicMock(return_value=_ok(""))
    ex = _build(runner, tmp_path)

    triples = ex.extract("It's a nice day.")

    assert triples == []
    log = tmp_path / "extraction_errors.log"
    assert not log.exists()


def test_extract_retries_on_failure_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr("brain.extraction.llm_adapters.time.sleep", lambda *_a, **_kw: None)
    success_stdout = json.dumps(
        {"subject": "x", "predicate": "p", "object": "y", "confidence": 0.7}
    )
    runner = MagicMock(
        side_effect=[
            subprocess.TimeoutExpired(cmd=["claude", "-p"], timeout=60),
            _ok(success_stdout),
        ]
    )
    ex = _build(runner, tmp_path, max_retries=2)

    triples = ex.extract("text")

    assert len(triples) == 1
    assert triples[0].subject == "x"
    assert runner.call_count == 2


def test_extract_returns_empty_after_max_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("brain.extraction.llm_adapters.time.sleep", lambda *_a, **_kw: None)
    runner = MagicMock(side_effect=subprocess.TimeoutExpired(cmd=["claude", "-p"], timeout=60))
    ex = _build(runner, tmp_path, max_retries=2)

    triples = ex.extract("text")

    assert triples == []
    assert runner.call_count == 3  # initial + 2 retries
    log_text = (tmp_path / "extraction_errors.log").read_text()
    assert "timeout" in log_text


def test_extract_raises_when_binary_missing(tmp_path):
    runner = MagicMock(side_effect=FileNotFoundError(2, "no such file", "claude"))
    ex = _build(runner, tmp_path)

    with pytest.raises(ExtractionError, match="claude binary not found"):
        ex.extract("text")
