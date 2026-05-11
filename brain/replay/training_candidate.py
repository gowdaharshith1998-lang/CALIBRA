"""Dataset-oriented replay candidates."""

from __future__ import annotations

from dataclasses import dataclass, field


CandidateType = (
    "belief_extraction",
    "tool_routing",
    "abstention",
    "skill_generation",
    "memory_update",
    "contradiction_detection",
)


@dataclass
class TrainingCandidate:
    id: str
    input_text: str
    target_text: str
    candidate_type: str
    confidence: float
    source_event_ids: tuple[str, ...] = ()
    source_node_ids: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("TrainingCandidate.id must be non-empty")
        if not self.input_text.strip():
            raise ValueError("TrainingCandidate.input_text must be non-empty")
        if not self.target_text.strip():
            raise ValueError("TrainingCandidate.target_text must be non-empty")
        if self.candidate_type not in CandidateType:
            raise ValueError(f"invalid candidate_type: {self.candidate_type!r}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("TrainingCandidate.confidence must be in [0, 1]")
