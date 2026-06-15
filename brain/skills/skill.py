"""Skill model and lifecycle transitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

SkillStage = Literal["candidate", "verified", "precise", "reflex", "deprecated"]
SkillRisk = Literal["low", "medium", "high"]
SkillExecutionMode = Literal["plan_only", "manual_review", "safe_auto"]


_ALLOWED_STAGES = ("candidate", "verified", "precise", "reflex", "deprecated")
_ALLOWED_RISKS = ("low", "medium", "high")
_ALLOWED_MODES = ("plan_only", "manual_review", "safe_auto")


def _normalize_time(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@dataclass
class Skill:
    id: str
    name: str
    description: str
    triggers: tuple[str, ...]
    procedure: tuple[str, ...]
    validators: tuple[str, ...] = ()
    failure_modes: tuple[str, ...] = ()
    stage: str = "candidate"
    risk: str = "medium"
    execution_mode: str = "plan_only"
    success_count: int = 0
    failure_count: int = 0
    reliability: float = 0.0
    source_event_ids: tuple[str, ...] = ()
    graph_node_ids: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Skill.id must be non-empty")
        if not self.name.strip():
            raise ValueError("Skill.name must be non-empty")
        if self.stage not in _ALLOWED_STAGES:
            raise ValueError(f"invalid skill stage: {self.stage!r}")
        if self.risk not in _ALLOWED_RISKS:
            raise ValueError(f"invalid skill risk: {self.risk!r}")
        if self.execution_mode not in _ALLOWED_MODES:
            raise ValueError(f"invalid execution_mode: {self.execution_mode!r}")
        if self.success_count < 0 or self.failure_count < 0:
            raise ValueError("counts must be non-negative")
        if self.reliability < 0.0 or self.reliability > 1.0:
            raise ValueError("reliability must be in [0, 1]")
        self.created_at = _normalize_time(self.created_at)
        self.updated_at = _normalize_time(self.updated_at)
        self.triggers = tuple(t.strip().lower() for t in self.triggers if t.strip())
        self.procedure = tuple(p.strip() for p in self.procedure if p.strip())
        self.validators = tuple(v.strip() for v in self.validators if v.strip())
        self.failure_modes = tuple(v.strip() for v in self.failure_modes if v.strip())

    def _touch(self) -> None:
        self.updated_at = datetime.now(UTC)

    def recompute_reliability(self) -> float:
        success = float(self.success_count)
        fail = float(self.failure_count)
        if success < 0 or fail < 0:
            raise ValueError("counts must be non-negative")
        self.reliability = (success + 1.0) / (success + fail + 2.0)
        return self.reliability

    def record_success(self, weight: float = 1.0) -> None:
        if weight < 0:
            raise ValueError("weight must be non-negative")
        self.success_count += weight
        self.recompute_reliability()
        self._touch()

    def record_failure(self, weight: float = 1.0) -> None:
        if weight < 0:
            raise ValueError("weight must be non-negative")
        self.failure_count += weight
        self.recompute_reliability()
        self._touch()

    def promote_if_ready(self) -> str:
        reliability = self.reliability

        if self.failure_count >= 3 and reliability < 0.25:
            self.stage = "deprecated"
            return self.stage

        if self.stage == "candidate" and self.success_count >= 1 and reliability >= 0.55:
            self.stage = "verified"
            self._touch()
            return self.stage

        if self.stage == "verified" and self.success_count >= 3 and reliability >= 0.75:
            self.stage = "precise"
            self._touch()
            return self.stage

        if (
            self.stage == "precise"
            and self.success_count >= 5
            and reliability >= 0.88
            and self.risk == "low"
        ):
            self.stage = "reflex"
            self._touch()
            return self.stage

        return self.stage

    def is_reflex_ready(self) -> bool:
        return (
            self.stage == "reflex"
            and self.success_count >= 5
            and self.risk == "low"
            and self.reliability >= 0.88
        )


__all__ = [
    "Skill",
    "SkillExecutionMode",
    "SkillRisk",
    "SkillStage",
]
