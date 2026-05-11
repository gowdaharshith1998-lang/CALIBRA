"""Base models for guarded local tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    tool_name: str
    action_type: str
    args: dict


@dataclass
class ToolResult:
    call_id: str
    ok: bool
    summary: str
    data: dict = field(default_factory=dict)


class SafeTool(Protocol):
    name: str
    action_types: tuple[str, ...]
    risk: str

    def dry_run(self, call: ToolCall) -> ToolResult:
        ...

    def execute(self, call: ToolCall) -> ToolResult:
        ...


__all__ = ["SafeTool", "ToolCall", "ToolResult"]
