"""Phase 41 multi-model router checks."""

from __future__ import annotations

from brain.router.model_router import route
from brain.router.task_classifier import classify_task


def test_task_classifier_routes_to_reasoning_role():
    assert classify_task("analyze evidence chains and summarize") == "reasoning"


def test_route_falls_back_when_model_missing():
    class _NoModelManager:
        def get(self, model_id: str):
            raise KeyError(model_id)

        def get_active(self):
            return type("active", (), {"id": "smollm2"})()

    report = route("analyze this issue", manager=_NoModelManager(), fallback="mock")

    assert report.role == "reasoning"
    assert report.model_id == "mock"


def test_teacher_path_uses_router_without_crash():
    report = route("teach a safe automation skill")
    assert report.role == "teacher"
