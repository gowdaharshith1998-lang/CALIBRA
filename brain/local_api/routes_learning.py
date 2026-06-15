"""Learning routes and safety guard introspection."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends

from .deps import runtime_dep
from .schemas import AdapterDryRunRequest, ExportDatasetRequest, LearningAdapterResponse
from .state import LocalApiRuntime

router = APIRouter(prefix="/learning", tags=["learning"])


def _serialize(payload: object) -> dict | list[dict] | tuple:
    if hasattr(payload, "model_dump"):
        return payload.model_dump()  # type: ignore[no-any-return]
    return payload.dict()  # type: ignore[no-any-return]


@router.get("/status")
def learning_status(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    quality_error = None
    try:
        quality = runtime.life_runtime.quality()
        weak_node_ids = tuple(getattr(quality, "weak_node_ids", ()) or ())
        duplicate_groups = tuple(getattr(quality, "duplicate_groups", ()) or ())
        recommended_actions = tuple(
            getattr(action, "name", str(action))
            for action in (getattr(quality, "recommended_actions", ()) or ())
        )
    except Exception as exc:  # pragma: no cover - defensive status endpoint.
        weak_node_ids = ()
        duplicate_groups = ()
        recommended_actions = ()
        quality_error = str(exc)
    active_model = runtime.life_runtime.model_manager.get_active()
    payload = {
        "training_enabled": runtime.settings.training_enabled,
        "raw_parameter_disabled": not runtime.settings.raw_param_enabled,
        "safe_mode_enabled": runtime.settings.safe_mode,
        "total_queued_jobs": len(runtime.automation_jobs),
        "trusted_examples": len(weak_node_ids),
        "latest_eval": "not run",
        "active_model_id": active_model.id if active_model else None,
        "weak_node_count": len(weak_node_ids),
        "duplicate_group_count": len(duplicate_groups),
        "recommended_actions": recommended_actions,
    }
    if quality_error is not None:
        payload["quality_error"] = quality_error
    return payload


@router.post("/export-dataset")
def export_dataset(
    payload: ExportDatasetRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    default_root = Path.home() / ".calibra" / "datasets"
    default_root.mkdir(parents=True, exist_ok=True)
    default_name = f"calibra_dataset_{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}.jsonl"
    target = Path(payload.path or (default_root / default_name))
    target = target.expanduser()
    if payload.dry_run:
        return {
            "accepted": True,
            "message": f"dataset export prepared for {target}",
            "adapter_id": "noop",
            "dataset_hash": hashlib.sha1(str(target).encode()).hexdigest()[:12],
        }

    lines = [json.dumps({"query": node.text}) for node in runtime.life_runtime.graph.all_nodes()]
    target.write_text("\\n".join(lines) + ("\\n" if lines else ""), encoding="utf-8")
    return {
        "accepted": True,
        "message": f"dataset exported to {target}",
        "dataset_size": len(lines),
        "path": str(target),
        "dataset_hash": hashlib.sha1(target.read_bytes()).hexdigest()[:12]
        if target.exists()
        else "",
    }


@router.post("/adapter-dry-run")
def adapter_dry_run(
    payload: AdapterDryRunRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    payload_dict = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    if payload.allow_raw_parameter_update and not runtime.settings.raw_param_enabled:
        accepted = False
    elif not runtime.settings.training_enabled:
        accepted = False
    else:
        accepted = True
    signature = hashlib.sha1(repr(sorted(payload_dict.items())).encode()).hexdigest()[:12]
    response = LearningAdapterResponse(
        accepted=bool(accepted),
        message=(
            "adapter dry-run accepted"
            if accepted
            else "raw-parameter updates are not allowed by current runtime settings"
        ),
        adapter_id=payload.adapter_name,
        dataset_hash=signature,
    )
    return _serialize(response)


@router.get("/evals")
def learning_evals(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    return {
        "training_enabled": runtime.settings.training_enabled,
        "raw_parameter_disabled": not runtime.settings.raw_param_enabled,
        "raw_parameter_updates": [],
    }
