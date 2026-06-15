"""Provider registry for model hub pulls."""

from __future__ import annotations

from collections.abc import Callable

from .hf_provider import HuggingFaceProvider
from .llama_cpp_provider import LlamaCppProvider
from .ollama_provider import OllamaProvider

_PROVIDER_FACTORIES: dict[str, Callable[[], object]] = {
    "hf": HuggingFaceProvider,
    "huggingface": HuggingFaceProvider,
    "ollama": OllamaProvider,
    "gguf": LlamaCppProvider,
    "llama.cpp": LlamaCppProvider,
    "gguf-local": LlamaCppProvider,
}


def register_provider(name: str, factory: Callable[[], object]) -> None:
    _PROVIDER_FACTORIES[name.strip().lower()] = factory


def available_providers() -> tuple[str, ...]:
    return tuple(sorted(_PROVIDER_FACTORIES.keys()))


def get_provider(provider: str):
    normalized = provider.strip().lower()
    if not normalized:
        raise ValueError("provider cannot be empty")
    factory = _PROVIDER_FACTORIES.get(normalized)
    if factory is None:
        raise KeyError(f"unknown provider: {provider!r}")
    return factory()


__all__ = ["available_providers", "get_provider", "register_provider"]
