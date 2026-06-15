"""Learning execution receipt."""

from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class LearningReceipt:
    job_id: str
    status: str
    outcome: str
    generated_at: datetime

    def __init__(
        self,
        *,
        job_id: str,
        status: str,
        outcome: str,
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "job_id", job_id)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "outcome", outcome)
        ts = datetime.now(UTC) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        object.__setattr__(self, "generated_at", ts)
