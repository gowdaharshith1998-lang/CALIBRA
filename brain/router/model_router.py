"""Route tasks across model roles."""

from __future__ import annotations

from brain.models import LocalModelManager

from .route_report import RouteReport
from .task_classifier import classify_task

_ROLE_TO_MODEL = {
    "fast": "smollm2",
    "reasoning": "smollm2",
    "coding": "smollm2",
    "verifier": "smollm2",
    "teacher": "smollm2",
}


def _model_available(manager: LocalModelManager | None, model_id: str) -> bool:
    if manager is None:
        return True
    try:
        manager.get(model_id)
        return True
    except Exception:
        return False


def route(
    task: str, manager: LocalModelManager | None = None, *, fallback: str = "mock"
) -> RouteReport:
    role = classify_task(task)
    model_id = _ROLE_TO_MODEL.get(role, "smollm2")

    if not _model_available(manager, model_id):
        model_id = fallback

    active = manager.get_active().id if manager is not None and manager.get_active() else fallback
    verifier_used = role in {"verifier", "teacher"}

    return RouteReport(
        task=task,
        role=role,
        model_id=model_id,
        verifier_used=verifier_used,
        active_model_id=active,
    )
