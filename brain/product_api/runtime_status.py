"""Runtime summary and smoke helpers for CLI inspection."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json

from brain.autonomy import PlanOnlyMissionRuntime
from brain.graph_memory import InMemoryGraphMemory
from brain.immune import evaluate_poison_text, is_quarantined
from brain.models import LocalModelManager

from .mission_summary import build_mission_summary
from .memory_summary import build_memory_summary
from .model_summary import build_model_summary


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_immune_summary(graph: InMemoryGraphMemory) -> dict:
    belief_nodes = [node for node in graph.all_nodes() if node.node_type == "belief"]
    states = Counter()
    quarantined_count = 0
    for node in belief_nodes:
        if is_quarantined(node):
            quarantined_count += 1
        states[evaluate_poison_text(node).state] += 1

    return {
        "node_count": len(belief_nodes),
        "quarantined_count": quarantined_count,
        "profile_states": dict(sorted(states.items())),
    }


def _build_skill_summary() -> dict:
    from brain.autonomy import ToolRegistry

    tools = ToolRegistry.with_defaults().list()
    return {
        "tool_count": len(tools),
        "auto_allowed": sum(1 for tool in tools if tool.auto_allowed),
        "requires_approval": sum(1 for tool in tools if tool.requires_approval),
    }


def build_runtime_status(
    *,
    graph: InMemoryGraphMemory | None = None,
    model_manager: LocalModelManager | None = None,
    mission_runtime: PlanOnlyMissionRuntime | None = None,
) -> dict:
    runtime_graph = graph or InMemoryGraphMemory()
    return {
        "generated_utc": _now_utc(),
        "ok": True,
        "memory_graph_summary": build_memory_summary(runtime_graph),
        "immune_summary": _build_immune_summary(runtime_graph),
        "skill_summary": _build_skill_summary(),
        "model_summary": build_model_summary(model_manager=model_manager),
        "autonomy_mission_summary": build_mission_summary(runtime=mission_runtime),
    }


def run_smoke() -> dict:
    status = build_runtime_status()
    return {"status": "ok", "payload": status}


if __name__ == "__main__":
    payload = build_runtime_status()
    print(json.dumps(payload, indent=2, sort_keys=True))


__all__ = [
    "build_runtime_status",
    "run_smoke",
]
