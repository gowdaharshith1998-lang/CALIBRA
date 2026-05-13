"""Carrier for intermediate reasoning metadata."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class ReasoningState:
    query: str
    drafts: tuple[str, ...]
    warnings: tuple[str, ...]
    created_at: datetime

    def __init__(
        self,
        *,
        query: str,
        drafts: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        created_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "drafts", tuple(drafts))
        object.__setattr__(self, "warnings", tuple(warnings))
        ts = datetime.now(timezone.utc) if created_at is None else created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "created_at", ts)
