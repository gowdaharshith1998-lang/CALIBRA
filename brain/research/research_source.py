"""Core research source model and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


ResearchSourceType = Literal[
    "web_page",
    "paper",
    "github_readme",
    "github_file",
    "official_doc",
    "manual_text",
]


_VALID_SOURCE_TYPES = {
    "web_page",
    "paper",
    "github_readme",
    "github_file",
    "official_doc",
    "manual_text",
}


@dataclass(frozen=True)
class ResearchSource:
    id: str
    source_type: str
    uri: str
    title: str
    text: str
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ResearchSource.id must be non-empty")
        if not self.source_type.strip():
            raise ValueError("ResearchSource.source_type must be non-empty")
        if self.source_type not in _VALID_SOURCE_TYPES:
            raise ValueError(f"unsupported research source_type: {self.source_type!r}")
        if not self.uri.strip():
            raise ValueError("ResearchSource.uri must be non-empty")
        if not self.title.strip():
            raise ValueError("ResearchSource.title must be non-empty")
        if not self.text.strip():
            raise ValueError("ResearchSource.text must be non-empty")

        # Enforce timezone-aware UTC for all timestamps.
        normalized = self.fetched_at
        if normalized.tzinfo is None:
            object.__setattr__(self, "fetched_at", normalized.replace(tzinfo=timezone.utc))
        else:
            object.__setattr__(self, "fetched_at", normalized.astimezone(timezone.utc))

