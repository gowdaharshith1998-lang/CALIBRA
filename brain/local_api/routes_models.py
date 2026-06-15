"""Model management routes."""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import APIRouter, Depends, HTTPException, status

from brain.models.resources import get_runtime_resources

from .deps import runtime_dep
from .schemas import ModelActivateRequest, ModelPullRequest
from .state import LocalApiRuntime

router = APIRouter(prefix="/models", tags=["models"])


# Cache the result of `/api/show` per ollama model_id for the lifetime of the
# process. The Ollama daemon is local so the call is fast, but the manifest
# rarely changes within a session.
_OLLAMA_SHOW_CACHE: dict[str, dict] = {}


def _fetch_ollama_metadata(model_id: str) -> dict:
    cached = _OLLAMA_SHOW_CACHE.get(model_id)
    if cached is not None:
        return cached

    enriched: dict = {}
    request = Request(
        "http://127.0.0.1:11434/api/show",
        data=json.dumps({"name": model_id}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=2.5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError):
        _OLLAMA_SHOW_CACHE[model_id] = enriched
        return enriched

    details = payload.get("details") or {}
    if isinstance(details, dict):
        quant = details.get("quantization_level")
        if isinstance(quant, str) and quant.strip():
            enriched["quantization"] = quant.strip()

    info = payload.get("model_info") or {}
    if isinstance(info, dict):
        for key in (
            "llama.context_length",
            "qwen2.context_length",
            "mistral.context_length",
            "gemma.context_length",
            "phi3.context_length",
        ):
            if key in info and isinstance(info[key], (int, float)):
                enriched["context"] = int(info[key])
                break
        if "context" not in enriched:
            for key, value in info.items():
                if key.endswith(".context_length") and isinstance(value, (int, float)):
                    enriched["context"] = int(value)
                    break

    _OLLAMA_SHOW_CACHE[model_id] = enriched
    return enriched


def _as_payload(manifest) -> dict:
    metadata = dict(manifest.metadata or {})
    if manifest.quantization and "quantization" not in metadata:
        metadata["quantization"] = manifest.quantization

    if manifest.provider == "ollama":
        enriched = _fetch_ollama_metadata(manifest.model_id)
        for key, value in enriched.items():
            metadata.setdefault(key, value)

    try:
        resources = get_runtime_resources(
            manifest.model_id,
            provider=manifest.provider,
        )
    except Exception:
        resources = {
            "ram_mb": None,
            "vram_mb": None,
            "cpu_percent": None,
            "loaded": False,
            "last_updated_utc": None,
        }

    return {
        "id": manifest.id,
        "name": manifest.name,
        "provider": manifest.provider,
        "source": manifest.source,
        "model_id": manifest.model_id,
        "local_path": manifest.local_path,
        "status": manifest.status,
        "active": manifest.active,
        "size_label": manifest.size_label,
        "capabilities": manifest.capabilities,
        "downloaded_at": manifest.downloaded_at.isoformat() if manifest.downloaded_at else None,
        "quantization": manifest.quantization,
        "metadata": metadata,
        "resources": resources,
    }


def _check_provider_enabled(runtime: LocalApiRuntime, provider: str) -> None:
    key = provider.lower()
    if key in {"hf", "huggingface"} and not runtime.settings.enable_huggingface:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Hugging Face provider disabled",
        )
    if key in {"ollama"} and not runtime.settings.enable_ollama:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Ollama provider disabled",
        )
    if key in {"gguf", "llama.cpp", "gguf-local"} and not runtime.settings.enable_llama_cpp:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="LlamaCpp/GGUF provider disabled",
        )


@router.get("")
def list_models(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    return {
        "models": [_as_payload(item) for item in runtime.model_hub.catalog()],
        "active_model_id": next(
            (item.id for item in runtime.model_hub.catalog() if item.active), None
        ),
    }


@router.get("/catalog")
def model_catalog(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    return {"catalog": [_as_payload(item) for item in runtime.model_hub.catalog()]}


@router.post("/pull")
def pull_model(payload: ModelPullRequest, runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    model = runtime.model_hub.get(payload.model_id)
    provider = payload.provider or (
        model.provider
        if model
        else payload.model_id.split(":", 1)[0]
        if ":" in payload.model_id
        else None
    )

    try:
        if not provider:
            if payload.model_id.lower().strip().endswith(".gguf"):
                provider = "gguf"
            else:
                provider = "hf"

        if provider:
            _check_provider_enabled(runtime, provider)
        result = runtime.model_hub.pull(
            payload.model_id,
            dry_run=payload.dry_run,
            provider_hint=payload.provider,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"unknown provider: {exc}"
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except HTTPException:
        raise

    runtime.sync_active_model()
    return _as_payload(result)


@router.post("/activate")
def activate_model(
    payload: ModelActivateRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    result = runtime.model_hub.activate(payload.model_id)
    runtime.sync_active_model()
    return _as_payload(result)


@router.post("/unload")
def unload_model(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    runtime.model_hub.deactivate()
    return {"status": "ok", "active_model_id": None}
