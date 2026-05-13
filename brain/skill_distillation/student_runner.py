"""Deterministic student runner stub."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StudentRunner:
    model_id: str

    def run(self, task: str, *, with_skill: str | None = None) -> str:
        if with_skill:
            return f"[{self.model_id}] skill-assisted output for: {with_skill}"
        return f"[{self.model_id}] attempt for: {task}"
