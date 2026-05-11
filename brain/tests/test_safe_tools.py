from __future__ import annotations

from brain.graph_memory import GraphNode, InMemoryGraphMemory
from brain.tools import (
    ContextCompileTool,
    DryRunToolExecutor,
    MemorySearchTool,
    ToolCall,
    ToolResult,
)


def test_memory_search_tool_dry_run_returns_ok():
    graph = InMemoryGraphMemory()
    tool = MemorySearchTool(graph)
    call = ToolCall("call-1", "memory_search", "search_memory", {"query": "debug"})

    result = tool.dry_run(call)

    assert result.ok is True
    assert "would search" in result.summary


def test_context_compile_tool_returns_prompt_and_context_data():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="node-1",
            node_type="belief",
            text="debug failures need reproducible tests",
            trust=0.9,
        )
    )
    tool = ContextCompileTool(graph)
    call = ToolCall("call-1", "context_compile", "compile_context", {"query": "debug"})

    result = tool.execute(call)

    assert result.ok is True
    assert "CALIBRA CONTEXT PACKET" in result.data["prompt"]
    assert result.data["fact_count"] == 1


def test_dry_run_executor_execute_without_allow_execute_returns_dry_run():
    graph = InMemoryGraphMemory()
    executor = DryRunToolExecutor()
    executor.register(MemorySearchTool(graph))
    call = ToolCall("call-1", "memory_search", "search_memory", {"query": "memory"})

    result = executor.execute(call)

    assert result.ok is True
    assert result.data["dry_run"] is True


def test_unknown_tool_fails_safely():
    result = DryRunToolExecutor().dry_run(
        ToolCall("call-1", "missing", "search_memory", {"query": "x"})
    )

    assert result.ok is False
    assert "unknown tool" in result.summary


def test_high_risk_tool_is_blocked():
    class HighRiskTool:
        name = "high_risk"
        action_types = ("write_file",)
        risk = "high"

        def dry_run(self, call: ToolCall) -> ToolResult:
            return ToolResult(call.id, True, "dry")

        def execute(self, call: ToolCall) -> ToolResult:
            return ToolResult(call.id, True, "executed")

    executor = DryRunToolExecutor()
    executor.register(HighRiskTool())

    result = executor.execute(
        ToolCall("call-1", "high_risk", "write_file", {}), allow_execute=True
    )

    assert result.ok is False
    assert "blocked" in result.summary
