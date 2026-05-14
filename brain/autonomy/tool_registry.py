"""Allowed autonomous tool registry."""

from __future__ import annotations

from dataclasses import dataclass, field

from .intent import ActionType
from .risk import risk_rank


@dataclass
class ToolSpec:
    name: str
    action_types: tuple[str, ...]
    risk: str
    auto_allowed: bool
    requires_approval: bool
    description: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ToolSpec.name must be non-empty")
        risk_rank(self.risk)
        self.action_types = tuple(self.action_types)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    @classmethod
    def with_defaults(cls) -> "ToolRegistry":
        registry = cls()
        for tool in (
            ToolSpec("memory_search", ("search_memory",), "low", True, False),
            ToolSpec("context_compile", ("compile_context",), "low", True, False),
            ToolSpec("scrape", ("scrape", "fetch_url"), "medium", True, False),
            ToolSpec("text_ingest", ("ingest_text",), "medium", False, True),
            ToolSpec("file_read", ("read_file",), "medium", False, True),
            ToolSpec("file_write", ("write_file",), "high", False, True),
            ToolSpec("command_runner", ("run_command",), "high", False, True),
            ToolSpec("url_fetch", ("fetch_url",), "medium", False, True),
            ToolSpec("message_sender", ("send_message",), "high", False, True),
            ToolSpec("model_trainer", ("train_model",), "critical", False, True),
            ToolSpec("file_delete", ("delete_file",), "critical", False, True),
        ):
            registry.register(tool)
        return registry

    def register(self, tool: ToolSpec) -> ToolSpec:
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def find_for_action(self, action_type: ActionType | str) -> list[ToolSpec]:
        return [tool for tool in self._tools.values() if action_type in tool.action_types]


__all__ = ["ToolRegistry", "ToolSpec"]
