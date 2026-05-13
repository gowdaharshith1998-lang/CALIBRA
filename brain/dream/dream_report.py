"""Dream report type."""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class DreamReport:
    duplicate_nodes: tuple[str, ...]
    stale_nodes: tuple[str, ...]
    contradictions: tuple[tuple[str, str], ...]
    consolidated_skills: tuple[str, ...]
    recommendations: tuple[str, ...]
    generated_at: datetime

    def __init__(
        self,
        *,
        duplicate_nodes: tuple[str, ...],
        stale_nodes: tuple[str, ...],
        contradictions: tuple[tuple[str, str], ...],
        consolidated_skills: tuple[str, ...],
        recommendations: tuple[str, ...] = (),
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "duplicate_nodes", duplicate_nodes)
        object.__setattr__(self, "stale_nodes", stale_nodes)
        object.__setattr__(self, "contradictions", contradictions)
        object.__setattr__(self, "consolidated_skills", consolidated_skills)
        object.__setattr__(self, "recommendations", recommendations)
        ts = datetime.now(timezone.utc) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", ts)
