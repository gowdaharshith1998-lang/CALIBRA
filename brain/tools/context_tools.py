"""Read-only context compilation safe tool."""

from __future__ import annotations

from brain.context import GraphContextBuilder
from brain.graph_memory import InMemoryGraphMemory

from .safe_tool import ToolCall, ToolResult


class ContextCompileTool:
    name = "context_compile"
    action_types = ("compile_context",)
    risk = "low"

    def __init__(self, graph: InMemoryGraphMemory):
        self.graph = graph
        self.builder = GraphContextBuilder(graph)

    def dry_run(self, call: ToolCall) -> ToolResult:
        query = str(call.args.get("query", ""))
        return ToolResult(
            call_id=call.id,
            ok=True,
            summary=f"would compile context for {query!r}",
            data={"dry_run": True, "query": query},
        )

    def execute(self, call: ToolCall) -> ToolResult:
        query = str(call.args.get("query", ""))
        limit = int(call.args.get("limit", 8))
        packet = self.builder.build(query, limit=limit)
        return ToolResult(
            call_id=call.id,
            ok=True,
            summary=f"compiled {len(packet.facts)} context facts",
            data={
                "prompt": packet.to_prompt(),
                "fact_count": len(packet.facts),
                "warnings": packet.warnings,
            },
        )


__all__ = ["ContextCompileTool"]
