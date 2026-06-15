"""Settings routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends

from .deps import runtime_dep
from .schemas import SettingsPayload
from .state import LocalApiRuntime

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("")
def get_settings(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    return {"settings": runtime.settings.to_payload()}


@router.post("")
def update_settings(
    payload: SettingsPayload, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    if payload.vault_path is not None:
        runtime.settings.vault_path = payload.vault_path
    if payload.model_cache_path is not None:
        cache_root = Path(payload.model_cache_path)
        cache_root.mkdir(parents=True, exist_ok=True)
        runtime.settings.model_cache_path = str(cache_root)
        runtime.model_cache_path = runtime.settings.model_cache_path
    runtime.settings.local_api_port = int(payload.local_api_port)
    runtime.settings.enable_ollama = bool(payload.enable_ollama)
    runtime.settings.enable_huggingface = bool(payload.enable_huggingface)
    runtime.settings.enable_llama_cpp = bool(payload.enable_llama_cpp)
    runtime.settings.safe_mode = bool(payload.safe_mode)
    runtime.settings.training_enabled = bool(payload.training_enabled)
    runtime.settings.raw_param_enabled = bool(payload.raw_param_enabled)
    runtime.settings.telemetry_enabled = bool(payload.telemetry_enabled)
    return {
        "status": "ok",
        "settings": runtime.settings.to_payload(),
    }
