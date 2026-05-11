"""Canonical export row for future Calibra LoRA datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, get_args

from brain.replay import TrainingCandidate
from brain.teachers import DatasetExample


CalibraExampleType = Literal[
    "belief_extraction",
    "tool_routing",
    "abstention",
    "skill_generation",
    "memory_update",
    "contradiction_detection",
    "context_compilation",
    "immune_review",
]

_ALLOWED_TYPES = set(get_args(CalibraExampleType))


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class CalibraDatasetExample:
    id: str
    example_type: str
    input_text: str
    target_text: str
    quality_score: float
    source_ids: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("CalibraDatasetExample.id must be non-empty")
        if not self.input_text.strip():
            raise ValueError("CalibraDatasetExample.input_text must be non-empty")
        if not self.target_text.strip():
            raise ValueError("CalibraDatasetExample.target_text must be non-empty")
        if self.example_type not in _ALLOWED_TYPES:
            raise ValueError(f"invalid example_type: {self.example_type!r}")
        if not (0.0 <= self.quality_score <= 1.0):
            raise ValueError("quality_score must be in [0, 1]")
        self.source_ids = tuple(str(source_id) for source_id in self.source_ids)
        self.created_at = _utc(self.created_at)

    @classmethod
    def from_teacher_example(cls, example: DatasetExample) -> "CalibraDatasetExample":
        return cls(
            id=example.id,
            example_type=example.example_type,
            input_text=example.input_text,
            target_text=example.target_text,
            quality_score=example.quality_score,
            source_ids=(example.source_task_id, *example.source_response_ids),
            metadata={**example.metadata, "source_kind": "teacher"},
        )

    @classmethod
    def from_training_candidate(
        cls, candidate: TrainingCandidate
    ) -> "CalibraDatasetExample":
        return cls(
            id=candidate.id,
            example_type=candidate.candidate_type,
            input_text=candidate.input_text,
            target_text=candidate.target_text,
            quality_score=candidate.confidence,
            source_ids=(*candidate.source_event_ids, *candidate.source_node_ids),
            metadata={**candidate.metadata, "source_kind": "training_candidate"},
        )


__all__ = ["CalibraDatasetExample", "CalibraExampleType"]
