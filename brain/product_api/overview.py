"""Composed overview payload used by product dashboards."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.autonomy import PlanOnlyMissionRuntime
from brain.graph_memory import InMemoryGraphMemory
from brain.models import LocalModelManager

from .memory_summary import build_memory_summary
from .mission_summary import build_mission_summary
from .model_summary import build_model_summary
from .runtime_status import _build_immune_summary


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_overview(
    graph: InMemoryGraphMemory | None = None,
    model_manager: LocalModelManager | None = None,
    mission_runtime: PlanOnlyMissionRuntime | None = None,
) -> dict:
    runtime_graph = graph or InMemoryGraphMemory()
    mission = build_mission_summary(runtime=mission_runtime)
    return {
        "generated_utc": _now_utc(),
        "memory": build_memory_summary(runtime_graph),
        "immune": _build_immune_summary(runtime_graph),
        "skills": {
            "planner": "PlanOnlyMissionRuntime",
            "tool_count": mission.get("tool_count", 0),
            "tool_names": mission.get("tool_names", ()),
        },
        "models": build_model_summary(model_manager=model_manager),
        "autonomy": mission,
    }


__all__ = ["build_overview"]
