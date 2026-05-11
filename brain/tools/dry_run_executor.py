"""Dry-run-first executor for safe local tools."""

from __future__ import annotations

from brain.autonomy import risk_rank

from .safe_tool import SafeTool, ToolCall, ToolResult


class DryRunToolExecutor:
    def __init__(self) -> None:
        self._tools: dict[str, SafeTool] = {}

    def register(self, tool: SafeTool) -> SafeTool:
        self._tools[tool.name] = tool
        return tool

    def dry_run(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.tool_name)
        if tool is None:
            return ToolResult(call.id, False, f"unknown tool: {call.tool_name}")
        return tool.dry_run(call)

    def execute(self, call: ToolCall, *, allow_execute: bool = False) -> ToolResult:
        tool = self._tools.get(call.tool_name)
        if tool is None:
            return ToolResult(call.id, False, f"unknown tool: {call.tool_name}")
        if not allow_execute:
            result = tool.dry_run(call)
            result.data = {**result.data, "dry_run": True}
            return result
        if risk_rank(tool.risk) > risk_rank("low"):
            return ToolResult(
                call.id,
                False,
                f"blocked execution for {tool.name}: risk {tool.risk}",
            )
        return tool.execute(call)


__all__ = ["DryRunToolExecutor"]
