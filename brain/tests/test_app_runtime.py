"""Phase 45 application runtime checks."""

from __future__ import annotations

from brain.app_runtime import local_api
from brain.app_runtime.health import HealthReport
from brain.app_runtime.service import run_service


def test_local_api_health_endpoints():
    assert HealthReport(status="ok", checks=("service",)).is_ok()
    assert local_api.status().status == "ok"
    assert local_api.model_status().status == "ok"


def test_service_exposes_runtime_summary():
    payload = run_service()

    assert "runtime_status" in payload
    assert payload["runtime_status"].tool_count > 0
