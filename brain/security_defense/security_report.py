"""Result container for defensive scans."""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class SecurityReport:
    file: str
    findings: tuple[str, ...]
    recommendations: tuple[str, ...]
    generated_at: datetime

    def __init__(
        self,
        *,
        file: str,
        findings: tuple[str, ...],
        recommendations: tuple[str, ...],
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "file", file)
        object.__setattr__(self, "findings", tuple(findings))
        object.__setattr__(self, "recommendations", tuple(recommendations))
        ts = datetime.now(timezone.utc) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", ts)
