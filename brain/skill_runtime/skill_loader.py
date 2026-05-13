"""Load available skills for execution-time matching."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class _SkillLike:
    id: str
    name: str
    description: str = ""
    task_type: str = ""
    markdown: str = ""
    tests: tuple[str, ...] = ()
    source_trace_ids: tuple[str, ...] = ()


@dataclass
class SkillLoader:
    skills: tuple[_SkillLike, ...] = field(default_factory=tuple)

    def as_map(self) -> dict[str, _SkillLike]:
        return {skill.id: skill for skill in self.skills}

    def ids(self) -> tuple[str, ...]:
        return tuple(skill.id for skill in self.skills)

    def names(self) -> tuple[str, ...]:
        return tuple(skill.name for skill in self.skills)
