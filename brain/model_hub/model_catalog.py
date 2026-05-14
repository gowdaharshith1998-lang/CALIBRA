"""Default model catalog seeds used by local model hub."""

from __future__ import annotations

from datetime import datetime
from typing import Final

from .model_manifest import LocalModelManifest


_DEFAULT_CAPABILITIES: Final = ("chat", "generate", "extract", "summarize", "route", "verify")


def _base_manifest(**overrides: object) -> LocalModelManifest:
    now = datetime.now().isoformat()
    return LocalModelManifest(
        id=str(overrides["id"]),
        name=str(overrides["name"]),
        provider=str(overrides["provider"]),
        source=str(overrides["source"]),
        model_id=str(overrides["model_id"]),
        local_path=None,
        quantization=None,
        size_label=str(overrides.get("size_label", "small")),
        capabilities=_DEFAULT_CAPABILITIES,
        status="not_downloaded",
        downloaded_at=None,
        active=False,
        metadata={"catalog_added_at": now},
    )


def default_catalog() -> tuple[LocalModelManifest, ...]:
    """Return the baseline catalog used across CLI and API calls."""
    return (
        _base_manifest(
            id="smollm2",
            name="HuggingFaceTB/SmolLM2-360M-Instruct",
            provider="hf",
            source="hf",
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            size_label="small",
        ),
        _base_manifest(
            id="qwen2.5-1.5b-instruct",
            name="Qwen/Qwen2.5-1.5B-Instruct",
            provider="hf",
            source="hf",
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            size_label="medium",
        ),
        _base_manifest(
            id="qwen2.5-3b-instruct",
            name="Qwen/Qwen2.5-3B-Instruct",
            provider="hf",
            source="hf",
            model_id="Qwen/Qwen2.5-3B-Instruct",
            size_label="large",
        ),
        _base_manifest(
            id="phi-3.5-mini-instruct",
            name="microsoft/Phi-3.5-mini-instruct",
            provider="hf",
            source="hf",
            model_id="microsoft/Phi-3.5-mini-instruct",
            size_label="small",
        ),
        _base_manifest(
            id="gemma-2-2b-it",
            name="google/gemma-2-2b-it",
            provider="hf",
            source="hf",
            model_id="google/gemma-2-2b-it",
            size_label="medium",
        ),
        _base_manifest(
            id="ollama-smollm2-360m",
            name="ollama:smollm2:360m",
            provider="ollama",
            source="ollama",
            model_id="smollm2:360m",
            size_label="small",
        ),
        _base_manifest(
            id="ollama-qwen2.5",
            name="ollama:qwen2.5",
            provider="ollama",
            source="ollama",
            model_id="qwen2.5",
            size_label="unknown",
        ),
        _base_manifest(
            id="ollama-llama3.2",
            name="ollama:llama3.2",
            provider="ollama",
            source="ollama",
            model_id="llama3.2",
            size_label="large",
        ),
        _base_manifest(
            id="ollama-mistral",
            name="ollama:mistral",
            provider="ollama",
            source="ollama",
            model_id="mistral",
            size_label="large",
        ),
        _base_manifest(
            id="gguf-local-file",
            name="gguf:local-file",
            provider="gguf",
            source="local",
            model_id="local-file",
            size_label="local",
        ),
    )


def catalog_by_id() -> dict[str, LocalModelManifest]:
    return {entry.id: entry for entry in default_catalog()}


__all__ = ["default_catalog", "catalog_by_id"]
