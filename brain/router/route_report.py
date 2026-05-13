"""Route report object."""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class RouteReport:
    task: str
    role: str
    model_id: str
    verifier_used: bool
    active_model_id: str
    generated_at: datetime

    def __init__(
        self,
        *,
        task: str,
        role: str,
        model_id: str,
        verifier_used: bool,
        active_model_id: str | None = None,
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "verifier_used", verifier_used)
        object.__setattr__(self, "active_model_id", active_model_id or "")
        ts = datetime.now(timezone.utc) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", ts)
