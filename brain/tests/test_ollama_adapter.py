"""Phase 5.1b — OllamaExtractor unit tests (subprocess fully mocked)."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import MagicMock

import pytest

from brain.extraction.base import Triple
from brain.extraction.ollama_adapter import OllamaExtractor


def test_ollama_adapter_constructs_with_default_model():
    ext = OllamaExtractor()
    assert ext.model == "phi4-mini"
    assert ext.timeout_s == 120


def test_ollama_adapter_builds_extraction_prompt():
    ext = OllamaExtractor()
    p = ext._build_extraction_prompt("hello")
    assert "hello" in p
    assert "triples" in p


def test_ollama_adapter_parses_triples_from_response():
    stdout = json.dumps(
        {
            "triples": [
                {
                    "subject": "user",
                    "predicate": "is_a",
                    "object": "chef",
                    "confidence": 0.9,
                }
            ]
        }
    )

    def runner(*_a, **_kw):
        m = MagicMock()
        m.returncode = 0
        m.stdout = stdout
        m.stderr = ""
        return m

    ext = OllamaExtractor(runner=runner)
    out = ext.extract("I am a chef.")
    assert len(out) == 1
    assert isinstance(out[0], Triple)
    assert out[0].subject == "user"
    assert out[0].object == "chef"


def test_ollama_adapter_handles_malformed_response():
    def runner(*_a, **_kw):
        m = MagicMock()
        m.returncode = 0
        m.stdout = "not json {{{"
        m.stderr = ""
        return m

    ext = OllamaExtractor(runner=runner)
    assert ext.extract("x") == []


def test_ollama_adapter_handles_timeout(monkeypatch):
    def boom(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="ollama", timeout=1)

    ext = OllamaExtractor(runner=boom)
    assert ext.extract("text") == []


def test_ollama_adapter_registered_in_extraction_init():
    from brain.extraction import OllamaExtractor as PublicOllama

    assert PublicOllama is OllamaExtractor

