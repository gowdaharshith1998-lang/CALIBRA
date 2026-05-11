"""Shared abstractions for language-model-based organs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Literal


OrganCapability = Literal[
    "generate",
    "chat",
    "extract",
    "summarize",
    "embed",
    "verify",
    "route",
]


@dataclass(frozen=True)
class OrganHealth:
    """Health/status snapshot for an organ."""

    name: str
    status: str
    model_id: str
    capabilities: tuple[str, ...]
    detail: str = ""


class NeuralOrgan(Protocol):
    """Protocol for a local or remote cognition organ."""

    name: str
    model_id: str
    capabilities: set[str]

    def healthcheck(self) -> OrganHealth:
        ...

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        ...

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 128,
    ) -> str:
        ...
