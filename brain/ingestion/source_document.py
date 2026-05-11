"""Source documents produced by ingestion entrypoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


SourceType = str


_VALID_SOURCE_TYPES = {
    "conversation",
    "terminal_log",
    "uploaded_file",
    "web_page",
    "manual_note",
    "model_output",
}


@dataclass
class SourceDocument:
    """Raw text bundle ready for claim extraction."""

    id: str
    source_type: SourceType
    text: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("SourceDocument.id must be non-empty")
        if self.source_type not in _VALID_SOURCE_TYPES:
            raise ValueError(f"unsupported source_type: {self.source_type!r}")
        if not self.text.strip():
            raise ValueError("SourceDocument.text must be non-empty")
        if self.created_at.tzinfo is None:
            self.created_at = self.created_at.replace(tzinfo=timezone.utc)
        else:
            self.created_at = self.created_at.astimezone(timezone.utc)
