"""In-memory checkpoint index for raw-parameter runs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckpointRecord:
    experiment_id: str
    checkpoint_path: str
    created_at: str


class CheckpointRegistry:
    def __init__(self) -> None:
        self.records: dict[str, CheckpointRecord] = {}

    def add(self, experiment_id: str, checkpoint_path: str, created_at: str | None = None) -> None:
        self.records[experiment_id] = CheckpointRecord(
            experiment_id=experiment_id,
            checkpoint_path=checkpoint_path,
            created_at=created_at or "",
        )

    def latest(self, experiment_id: str) -> CheckpointRecord | None:
        return self.records.get(experiment_id)
