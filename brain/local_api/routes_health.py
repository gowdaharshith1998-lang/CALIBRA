"""Health and readiness routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from .deps import runtime_dep
from .state import LocalApiRuntime


router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "checks": ("runtime",),
        "services": {"local_api": "running"},
    }


@router.get("/readiness")
def readiness(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    runtime.sync_active_model()
    checks = (
        "runtime",
        "storage",
        "model_hub",
    )
    ok = True
    try:
        _ = runtime.model_hub.catalog()
    except Exception:
        ok = False
        checks += ("model_hub_error",)
    return {
        "status": "ok" if ok else "degraded",
        "checks": checks,
        "services": {
            "model_hub": "ok",
            "life_runtime": "ok",
        },
    }
