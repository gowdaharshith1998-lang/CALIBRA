"""Local API runtime compatibility layer."""

from __future__ import annotations

from brain.life import LifeRuntime
from brain.models import LocalModelManager
from brain.product_api.memory_summary import build_memory_summary
from brain.product_api.model_summary import build_model_summary

from .health import HealthReport


def _runtime_snapshot(vault_path: str | None = None) -> tuple[dict, str]:
    runtime = LifeRuntime(vault_path=vault_path)
    status = runtime.status()
    checks: list[str] = ["runtime", "tools"]
    blocked: list[str] = []

    if status.tool_count <= 0:
        blocked.append("no_tools_configured")

    if blocked:
        checks.extend(blocked)

    return (
        {
            "node_count": status.node_count,
            "edge_count": status.edge_count,
            "belief_count": status.belief_count,
            "evidence_count": status.evidence_count,
            "active_model_id": status.active_model_id,
            "tool_count": status.tool_count,
            "tool_allowance": {
                "auto_allowed": status.auto_allowed,
                "requires_approval": status.requires_approval,
            },
            "generated_at_utc": status.generated_at.isoformat(),
            "checks": tuple(checks),
        },
        "ok" if not blocked else "degraded",
    )


def _model_snapshot(
    model_manager: LocalModelManager | None = None,
) -> tuple[dict, str, tuple[str, ...]]:
    manager = model_manager or LocalModelManager()
    models = manager.healthcheck()
    checks: list[str] = ["model_manager"]
    status = "ok"

    if not models.get("safe", True):
        checks.append("model_health_error")
        status = "degraded"
    active_model_id = models.get("active_model_id")
    if active_model_id is None:
        checks.append("no_active_model")

    summary = {
        "active_model_id": models["active_model_id"],
        "model_count": models["count"] if "count" in models else len(models.get("models", ())),
        "safe": models.get("safe", True),
        "models": models.get("models", ()),
        "summary": build_model_summary(model_manager=manager),
    }
    return summary, status, tuple(checks)


def status() -> HealthReport:
    try:
        snapshot, health = _runtime_snapshot()
    except Exception as exc:
        return HealthReport(status="degraded", checks=("runtime_error", type(exc).__name__))
    return HealthReport(status=health, checks=tuple(snapshot["checks"]))


def model_status() -> HealthReport:
    try:
        _, health, checks = _model_snapshot()
    except Exception as exc:
        return HealthReport(status="degraded", checks=("model_manager_error", type(exc).__name__))
    return HealthReport(status=health, checks=checks)


def memory_summary(vault_path: str | None = None) -> dict:
    try:
        runtime = LifeRuntime(vault_path=vault_path)
        runtime_status, status = _runtime_snapshot(vault_path=vault_path)
        if status != "ok":
            return {"status": status, "runtime_status": runtime_status}

        model_manager = LocalModelManager()
        model_summary, model_status, _model_checks = _model_snapshot(model_manager)
        if model_status != "ok":
            return {
                "status": model_status,
                "runtime_status": runtime_status,
                "model_summary": model_summary,
                "model_checks": _model_checks,
            }
        return {
            "status": "ok",
            "runtime_status": runtime_status,
            "memory_summary": build_memory_summary(runtime.graph),
            "model_summary": model_summary,
        }
    except Exception as exc:
        return {"status": "degraded", "error": type(exc).__name__, "message": str(exc)}
