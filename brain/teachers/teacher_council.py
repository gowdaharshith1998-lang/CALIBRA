"""Storage for multiple teacher outputs."""

from __future__ import annotations

from collections import defaultdict

from .teacher import TeacherModel
from .teacher_response import TeacherResponse


class TeacherCouncil:
    def __init__(self, teachers: list[TeacherModel]):
        if not teachers:
            raise ValueError("TeacherCouncil requires at least one teacher")
        self.teachers = tuple(teachers)
        self._teacher_ids = {teacher.id for teacher in teachers}
        self._responses_by_task: dict[str, list[TeacherResponse]] = defaultdict(list)

    def register_response(self, response: TeacherResponse) -> None:
        if response.teacher_id not in self._teacher_ids:
            raise ValueError(f"unknown teacher id: {response.teacher_id!r}")
        self._responses_by_task[response.task_id].append(response)

    def responses_for_task(self, task_id: str) -> list[TeacherResponse]:
        responses = self._responses_by_task.get(task_id, [])
        return list(sorted(responses, key=lambda response: response.created_at))
