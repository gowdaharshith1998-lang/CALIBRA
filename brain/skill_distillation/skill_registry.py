"""Simple on-disk skill registry for distilled artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .skill_file import SkillFile


@dataclass
class SkillRegistry:
    storage_path: str | None = None
    _skills: dict[str, SkillFile] = None

    def __post_init__(self) -> None:
        if self._skills is None:
            self._skills = {}

    @staticmethod
    def _normalize_path(path: str | None) -> Path | None:
        return Path(path).expanduser() if path else None

    def register(self, skill: SkillFile) -> str:
        skill_id = skill.id or f"skill-{uuid4().hex[:12]}"
        self._skills[skill_id] = SkillFile(
            id=skill_id,
            name=skill.name,
            description=skill.description,
            task_type=skill.task_type,
            markdown=skill.markdown,
            tests=skill.tests,
            source_trace_ids=skill.source_trace_ids,
            created_at=skill.created_at,
        )
        return skill_id

    def get(self, skill_id: str) -> SkillFile | None:
        return self._skills.get(skill_id)

    def list_skills(self) -> tuple[SkillFile, ...]:
        return tuple(sorted(self._skills.values(), key=lambda item: item.id))

    def _read_record(self, path: Path) -> SkillFile | None:
        metadata_path = path.with_suffix(".json")
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            markdown = path.read_text(encoding="utf-8")
            payload = {
                "id": path.stem,
                "name": path.stem,
                "description": "",
                "task_type": "procedural",
                "tests": [],
                "source_trace_ids": [],
            }
            return SkillFile(
                id=payload["id"],
                name=payload["name"],
                description=payload["description"],
                task_type=payload["task_type"],
                markdown=markdown,
                tests=tuple(payload["tests"]),
                source_trace_ids=tuple(payload["source_trace_ids"]),
            )

        return SkillFile(
            id=payload.get("id", path.stem),
            name=payload.get("name", path.stem),
            description=payload.get("description", ""),
            task_type=payload.get("task_type", "procedural"),
            markdown=path.read_text(encoding="utf-8"),
            tests=tuple(payload.get("tests", ())),
            source_trace_ids=tuple(payload.get("source_trace_ids", ())),
        )

    def load(self) -> tuple[SkillFile, ...]:
        root = self._normalize_path(self.storage_path)
        if root is None or not root.exists():
            return self.list_skills()

        loaded: list[SkillFile] = []
        for path in sorted(root.glob("*.md")):
            skill = self._read_record(path)
            if skill is not None:
                loaded.append(skill)

        self._skills = {skill.id: skill for skill in loaded}
        return self.list_skills()

    def save(self) -> None:
        root = self._normalize_path(self.storage_path)
        if root is None:
            return

        root.mkdir(parents=True, exist_ok=True)
        for skill in self.list_skills():
            skill_path = root / f"{skill.id}.md"
            metadata_path = skill_path.with_suffix(".json")
            skill_path.write_text(skill.markdown, encoding="utf-8")
            metadata = {
                "id": skill.id,
                "name": skill.name,
                "description": skill.description,
                "task_type": skill.task_type,
                "tests": list(skill.tests),
                "source_trace_ids": list(skill.source_trace_ids),
                "created_at": skill.created_at.isoformat(),
            }
            metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
