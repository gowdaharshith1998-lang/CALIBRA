"""Teacher task envelopes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args


TeacherTaskType = Literal[
    "belief_extraction",
    "tool_routing",
    "abstention",
    "skill_generation",
    "memory_update",
    "contradiction_detection",
    "critique",
]

_ALLOWED_TYPES = set(get_args(TeacherTaskType))


@dataclass
class TeacherTask:
    id: str
    task_type: str
    input_text: str
    instructions: str
    expected_format: str = "json"
    source_ids: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("TeacherTask.id must be non-empty")
        if self.task_type not in _ALLOWED_TYPES:
            raise ValueError(f"invalid task_type: {self.task_type!r}")
        if not self.input_text.strip():
            raise ValueError("TeacherTask.input_text must be non-empty")
        if not self.instructions.strip():
            raise ValueError("TeacherTask.instructions must be non-empty")
