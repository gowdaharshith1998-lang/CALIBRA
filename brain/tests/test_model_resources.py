"""Tests for per-model resource attribution."""

from __future__ import annotations

import time

import pytest

from brain.models.resources import get_runtime_resources, reset_cache


@pytest.fixture(autouse=True)
def _isolated_cache():
    reset_cache()
    yield
    reset_cache()


def test_ollama_loaded_model_returns_real_ram_vram():
    payload = {
        "models": [
            {
                "name": "smollm2:360m",
                "size": 1024 * 1024 * 600,  # 600 MB
                "size_vram": 1024 * 1024 * 400,  # 400 MB
            }
        ]
    }
    cache: dict = {}
    result = get_runtime_resources(
        "smollm2:360m",
        provider="ollama",
        ps_fetcher=lambda: payload,
        cpu_provider=lambda: 17.5,
        cache=cache,
    )
    assert result["loaded"] is True
    assert result["vram_mb"] == 400.0
    assert result["ram_mb"] == 200.0
    assert result["cpu_percent"] == 17.5
    assert result["last_updated_utc"] is not None


def test_ollama_empty_response_marks_unloaded():
    cache: dict = {}
    result = get_runtime_resources(
        "smollm2:360m",
        provider="ollama",
        ps_fetcher=lambda: {"models": []},
        cpu_provider=lambda: None,
        cache=cache,
    )
    assert result["loaded"] is False
    assert result["ram_mb"] is None
    assert result["vram_mb"] is None
    assert result["cpu_percent"] is None


def test_non_ollama_returns_none_resources():
    cache: dict = {}
    result = get_runtime_resources(
        "meta-llama/Llama-3-8B",
        provider="hf",
        ps_fetcher=lambda: {"models": []},
        cache=cache,
    )
    assert result["loaded"] is False
    assert result["ram_mb"] is None
    assert result["vram_mb"] is None
    assert result["cpu_percent"] is None


def test_ollama_unreachable_returns_unloaded():
    cache: dict = {}
    result = get_runtime_resources(
        "smollm2:360m",
        provider="ollama",
        ps_fetcher=lambda: (_ for _ in ()).throw(ConnectionError("ollama down")),
        cache=cache,
    )
    assert result["loaded"] is False
    assert result["ram_mb"] is None


def test_cache_ttl_respected_for_repeated_calls():
    cache: dict = {}
    call_count = {"n": 0}

    def fetcher() -> dict:
        call_count["n"] += 1
        return {
            "models": [
                {
                    "name": "smollm2:360m",
                    "size": 1024 * 1024 * 600,
                    "size_vram": 1024 * 1024 * 400,
                }
            ]
        }

    first = get_runtime_resources(
        "smollm2:360m",
        provider="ollama",
        ps_fetcher=fetcher,
        cpu_provider=lambda: None,
        cache=cache,
    )
    second = get_runtime_resources(
        "smollm2:360m",
        provider="ollama",
        ps_fetcher=fetcher,
        cpu_provider=lambda: None,
        cache=cache,
    )

    assert call_count["n"] == 1
    assert first["vram_mb"] == second["vram_mb"]


def test_provider_none_falls_back_to_ollama_lookup():
    cache: dict = {}
    payload = {
        "models": [
            {
                "name": "smollm2:360m",
                "size": 1024 * 1024 * 1024,
                "size_vram": 1024 * 1024 * 512,
            }
        ]
    }
    result = get_runtime_resources(
        "smollm2:360m",
        ps_fetcher=lambda: payload,
        cpu_provider=lambda: 12.0,
        cache=cache,
    )
    assert result["loaded"] is True
    assert result["vram_mb"] == 512.0
