"""Security and policy visibility endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status

from brain.security_defense import SecurityReport, scan_code

from .deps import runtime_dep
from .schemas import SecurityScanRequest, SecurityScanResponse, SecurityStatusResponse
from .state import LocalApiRuntime


router = APIRouter(prefix="/security", tags=["security"])


def _serialize_report(report: SecurityReport) -> dict:
    findings = report.findings
    blocked_actions = []
    if any(item == "eval(" for item in findings):
        blocked_actions.append("eval")
    if any(item == "exec(" for item in findings):
        blocked_actions.append("exec")
    if any(item in {"subprocess", "popen"} for item in findings):
        blocked_actions.append("process_spawn")
    return {
        "file": report.file,
        "findings": findings,
        "recommendations": report.recommendations,
        "blocked_actions": tuple(blocked_actions),
        "generated_at_utc": report.generated_at.isoformat(),
    }


@router.get("/status")
def security_status(
    request: Request,
    runtime: LocalApiRuntime = Depends(runtime_dep),
) -> dict:
    runtime.sync_active_model()
    base: list[str] = []
    if not runtime.settings.safe_mode:
        base.append("safe_mode_disabled")
    if runtime.settings.raw_param_enabled:
        base.append("raw_parameter_updates_enabled")
    if not runtime.settings.training_enabled:
        base.append("training_disabled")

    return SecurityStatusResponse(
        local_only=bool(getattr(request.app.state, "local_only", True)),
        raw_parameter_disabled=not runtime.settings.raw_param_enabled,
        safe_mode_enabled=runtime.settings.safe_mode,
        training_enabled=runtime.settings.training_enabled,
        unsafe_action_blocks=tuple(base),
        reward_hacking_checks=("model_policy", "memory_quality", "automation_approval"),
        policy_gates=("approval_required", "local_only"),
        policy_checks=("model_download_explicit", "learning_gated", "raw_param_gated"),
    ).model_dump()


@router.post("/scan")
def security_scan(
    payload: SecurityScanRequest = Body(default=SecurityScanRequest()),
    runtime: LocalApiRuntime = Depends(runtime_dep),
) -> dict:
    if not runtime.settings.safe_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="security scan requires safe mode",
        )
    target = (payload.target or "").strip()
    if not target:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="security scan target path required",
        )
    path = Path(target).expanduser()
    if not path.exists() or not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"scan target not found: {target}",
        )
    source = path.read_text(encoding="utf-8", errors="ignore")
    findings = scan_code(source)
    recommendations = (
        "Avoid eval/exec in executable paths."
        if "eval(" in source.lower() or "exec(" in source.lower()
        else "No critical unsafe pattern matches found."
    )
    payload_report = SecurityReport(
        file=str(path),
        findings=tuple(findings),
        recommendations=(recommendations,) if recommendations else (),
    )
    _ = runtime
    return SecurityScanResponse(**_serialize_report(payload_report)).model_dump()
