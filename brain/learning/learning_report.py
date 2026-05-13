"""Learning report for distillation output."""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class LearningReport:
    total_examples: int
    exported: bool
    dataset_path: str | None
    generated_at: datetime

    def __init__(
        self,
        *,
        total_examples: int,
        exported: bool,
        dataset_path: str | None,
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "total_examples", total_examples)
        object.__setattr__(self, "exported", exported)
        object.__setattr__(self, "dataset_path", dataset_path)
        ts = datetime.now(timezone.utc) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", ts)
