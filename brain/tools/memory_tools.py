"""Read-only memory search safe tool."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory

from .safe_tool import ToolCall, ToolResult


class MemorySearchTool:
    name = "memory_search"
    action_types = ("search_memory",)
    risk = "low"

    def __init__(self, graph: InMemoryGraphMemory):
        self.graph = graph

    def dry_run(self, call: ToolCall) -> ToolResult:
        query = str(call.args.get("query", ""))
        return ToolResult(
            call_id=call.id,
            ok=True,
            summary=f"would search memory for {query!r}",
            data={"dry_run": True, "query": query},
        )

    def execute(self, call: ToolCall) -> ToolResult:
        query = str(call.args.get("query", ""))
        limit = int(call.args.get("limit", 8))
        nodes = self.graph.find_by_text(query, limit=limit, allow_zero_overlap=True)
        return ToolResult(
            call_id=call.id,
            ok=True,
            summary=f"found {len(nodes)} memory nodes",
            data={
                "node_ids": tuple(node.id for node in nodes),
                "texts": tuple(node.text for node in nodes),
            },
        )


__all__ = ["MemorySearchTool"]
