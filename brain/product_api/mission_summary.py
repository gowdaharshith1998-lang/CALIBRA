"""Autonomy mission summaries for product payloads."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.autonomy import ToolRegistry, ToolSpec


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_mission_summary(runtime=None) -> dict:
    registry = ToolRegistry.with_defaults()
    tools = registry.list()

    return {
        "summary_generated_utc": _now_utc(),
        "runtime_available": runtime is not None,
        "planner_type": "PlanOnlyMissionRuntime",
        "tool_count": len(tools),
        "tool_names": tuple(sorted(tool.name for tool in tools)),
        "auto_allowed_count": sum(1 for tool in tools if tool.auto_allowed),
    }


__all__ = ["build_mission_summary"]
