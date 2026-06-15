"""App readiness report used by install preflight."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from brain.app_runtime import service
from brain.autonomy import ToolRegistry
from brain.life import LifeRuntime
from brain.models import LocalModelManager


@dataclass(frozen=True)
class AppReadinessReport:
    backend_ok: bool
    local_model_ok: bool
    graph_memory_ok: bool
    skill_registry_ok: bool
    app_runtime_ok: bool
    training_safe_mode: bool
    raw_param_disabled: bool
    blockers: tuple[str, ...]
    generated_at: datetime

    def __init__(
        self,
        *,
        backend_ok: bool,
        local_model_ok: bool,
        graph_memory_ok: bool,
        skill_registry_ok: bool,
        app_runtime_ok: bool,
        training_safe_mode: bool,
        raw_param_disabled: bool,
        blockers: tuple[str, ...],
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "backend_ok", backend_ok)
        object.__setattr__(self, "local_model_ok", local_model_ok)
        object.__setattr__(self, "graph_memory_ok", graph_memory_ok)
        object.__setattr__(self, "skill_registry_ok", skill_registry_ok)
        object.__setattr__(self, "app_runtime_ok", app_runtime_ok)
        object.__setattr__(self, "training_safe_mode", training_safe_mode)
        object.__setattr__(self, "raw_param_disabled", raw_param_disabled)
        object.__setattr__(self, "blockers", tuple(blockers))
        ts = datetime.now(UTC) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        object.__setattr__(self, "generated_at", ts)


def assess_readiness() -> AppReadinessReport:
    blockers: list[str] = []

    try:
        runtime = LifeRuntime()
        backend_ok = bool(runtime.status().node_count >= 0)
        graph_memory_ok = True
    except Exception as exc:
        backend_ok = False
        graph_memory_ok = False
        blockers.append(f"runtime_error:{type(exc).__name__}")

    try:
        model_manager = LocalModelManager()
        model_health = model_manager.healthcheck()
        local_model_ok = (
            bool(model_health.get("safe")) and len(tuple(model_health.get("models", ()))) > 0
        )
        if not local_model_ok:
            blockers.append("no_model_profiles")
    except Exception as exc:
        local_model_ok = False
        blockers.append(f"model_error:{type(exc).__name__}")

    tools = ToolRegistry.with_defaults().list()
    skill_registry_ok = len(tools) > 0
    if not skill_registry_ok:
        blockers.append("empty_tool_registry")

    runtime_health = service.health()
    app_runtime_ok = runtime_health.is_ok()
    if not app_runtime_ok:
        blockers.extend(runtime_health.checks)

    report = AppReadinessReport(
        backend_ok=backend_ok,
        local_model_ok=local_model_ok,
        graph_memory_ok=graph_memory_ok,
        skill_registry_ok=skill_registry_ok,
        app_runtime_ok=app_runtime_ok,
        training_safe_mode=True,
        raw_param_disabled=True,
        blockers=tuple(blockers),
    )
    return report
