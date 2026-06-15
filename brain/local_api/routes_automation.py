"""Automation routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from .deps import runtime_dep
from .schemas import AutomationJob, AutomationRequest
from .state import LocalApiRuntime

router = APIRouter(prefix="/automation", tags=["automation"])


def _serialize(payload: object) -> dict | list[dict] | tuple:
    if hasattr(payload, "model_dump"):
        return payload.model_dump()  # type: ignore[no-any-return]
    return payload.dict()  # type: ignore[no-any-return]


@router.post("/run")
def run_automation(
    payload: AutomationRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    report = runtime.life_runtime.auto(payload.goal)
    job = runtime.record_job(
        goal=payload.goal,
        actions_taken=report.actions_taken,
        unsafe_actions_blocked=report.unsafe_actions_blocked,
        weights_mutated=report.weights_mutated,
    )
    payload = AutomationJob(
        job_id=job["job_id"],
        goal=payload.goal,
        unsafe_actions_blocked=job["unsafe_actions_blocked"],
        actions_taken=job["actions_taken"],
        weights_mutated=job["weights_mutated"],
        status="done",
    )
    return _serialize(payload)


@router.get("/jobs")
def list_jobs(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    return {"jobs": [_serialize(AutomationJob(**job)) for job in runtime.automation_jobs]}
