"""Application runtime service facade."""

from __future__ import annotations

from .health import HealthReport
from brain.life import LifeRuntime




def run_service(*, vault_path: str | None = None) -> dict:
    runtime = LifeRuntime(vault_path=vault_path)
    status = runtime.status()
    return {
        "runtime_status": status,
        "tool_count": status.tool_count,
    }


def health() -> HealthReport:
    try:
        runtime = LifeRuntime()
        status = runtime.status()

        checks: list[str] = ["runtime", "tools"]
        service_ok = True
        if status.tool_count <= 0:
            checks.append("no_tools_configured")
            service_ok = False

        return HealthReport(status="ok" if service_ok else "degraded", checks=tuple(checks))
    except Exception as exc:
        return HealthReport(status="degraded", checks=("runtime_error", type(exc).__name__))
