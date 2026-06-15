"""Teacher model descriptors used by the teacher council."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args

TeacherCapability = Literal[
    "belief_extraction",
    "tool_routing",
    "abstention",
    "skill_generation",
    "memory_update",
    "critique",
    "verification",
]

_ALLOWED_CAPABILITIES = set(get_args(TeacherCapability))


@dataclass
class TeacherModel:
    id: str
    name: str
    provider: str
    capabilities: tuple[str, ...]
    trust: float = 0.5
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("TeacherModel.id must be non-empty")
        if not self.name.strip():
            raise ValueError("TeacherModel.name must be non-empty")
        if not self.provider.strip():
            raise ValueError("TeacherModel.provider must be non-empty")
        if not self.capabilities:
            raise ValueError("TeacherModel.capabilities must be non-empty")
        invalid = [
            capability
            for capability in self.capabilities
            if capability not in _ALLOWED_CAPABILITIES
        ]
        if invalid:
            raise ValueError(f"invalid capabilities: {', '.join(invalid)}")
        if not (0.0 <= self.trust <= 1.0):
            raise ValueError("TeacherModel.trust must be in [0, 1]")
