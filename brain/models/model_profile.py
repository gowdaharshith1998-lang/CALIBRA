"""Data models for Calibra local model management."""

from __future__ import annotations

from dataclasses import dataclass, field

from typing import Literal

ModelStatus = Literal["available", "active", "unavailable", "loading", "error"]
ModelCapability = Literal[
    "chat",
    "generate",
    "extract",
    "summarize",
    "embed",
    "route",
    "verify",
]


@dataclass
class ModelProfile:
    id: str
    name: str
    provider: str
    model_id: str
    path: str
    size_label: str
    capabilities: tuple[str, ...]
    status: ModelStatus
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ModelProfile.id must be non-empty")
        if not self.name.strip():
            raise ValueError("ModelProfile.name must be non-empty")
        if not self.provider.strip():
            raise ValueError("ModelProfile.provider must be non-empty")
        if not self.model_id.strip():
            raise ValueError("ModelProfile.model_id must be non-empty")
        if not isinstance(self.status, str):
            raise ValueError("ModelProfile.status must be a string")
        if self.status not in ("available", "active", "unavailable", "loading", "error"):
            raise ValueError(f"invalid model status: {self.status!r}")
        self.capabilities = tuple(sorted(set(self.capabilities)))


__all__ = ["ModelCapability", "ModelProfile", "ModelStatus"]
