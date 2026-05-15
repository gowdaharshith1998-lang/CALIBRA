"""Per-model runtime resource accounting.

For Ollama models we hit ``/api/ps`` and attribute VRAM / total RAM to a
specific running model. For non-Ollama backends we have no way to attribute a
process to a specific weights file, so we return ``None`` honestly rather
than fake numbers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import psutil


_CACHE_TTL_SECONDS = 5.0
_OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"
_LOCK = Lock()


@dataclass
class _CachedRuntime:
    expires_at: float
    payload: dict


_cache: dict[str, _CachedRuntime] = {}


def _now() -> float:
    return time.monotonic()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fetch_ollama_ps(
    fetch: Optional[Callable[[], dict]] = None,
    timeout: float = 1.0,
) -> dict | None:
    if fetch is not None:
        try:
            return fetch()
        except Exception:
            return None

    request = Request(_OLLAMA_PS_URL, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _find_ollama_process_cpu() -> float | None:
    for proc in psutil.process_iter(attrs=["name"]):
        try:
            name = proc.info.get("name") or ""
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if name.lower().startswith("ollama"):
            try:
                return proc.cpu_percent(interval=0.5)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return None
    return None


def _ollama_resources_for(
    model_id: str,
    ps_payload: dict,
    *,
    cpu_provider: Optional[Callable[[], float | None]] = None,
) -> dict:
    models = ps_payload.get("models")
    if not isinstance(models, list):
        models = []
    match = None
    for entry in models:
        if not isinstance(entry, dict):
            continue
        if entry.get("name") == model_id or entry.get("model") == model_id:
            match = entry
            break

    if match is None:
        return {
            "ram_mb": None,
            "vram_mb": None,
            "cpu_percent": None,
            "loaded": False,
            "last_updated_utc": _now_iso(),
        }

    size = match.get("size") or 0
    size_vram = match.get("size_vram") or 0
    try:
        size = int(size)
        size_vram = int(size_vram)
    except (TypeError, ValueError):
        size = 0
        size_vram = 0
    ram_bytes = max(size - size_vram, 0)
    vram_bytes = max(size_vram, 0)

    cpu_percent: float | None
    if cpu_provider is not None:
        try:
            cpu_percent = cpu_provider()
        except Exception:
            cpu_percent = None
    else:
        cpu_percent = _find_ollama_process_cpu()

    return {
        "ram_mb": round(ram_bytes / (1024 * 1024), 1) if ram_bytes else None,
        "vram_mb": round(vram_bytes / (1024 * 1024), 1) if vram_bytes else None,
        "cpu_percent": round(cpu_percent, 1) if cpu_percent is not None else None,
        "loaded": True,
        "last_updated_utc": _now_iso(),
    }


def get_runtime_resources(
    model_id: str,
    *,
    provider: str | None = None,
    ps_fetcher: Optional[Callable[[], dict | None]] = None,
    cpu_provider: Optional[Callable[[], float | None]] = None,
    cache: dict[str, _CachedRuntime] | None = None,
) -> dict:
    """Return resource usage for a model.

    For Ollama models this returns real values when the model is loaded in the
    daemon. For other providers we return None — there is no way to attribute a
    process to a specific weights file without invasive instrumentation.
    """
    if provider is not None and provider.lower() != "ollama":
        return {
            "ram_mb": None,
            "vram_mb": None,
            "cpu_percent": None,
            "loaded": False,
            "last_updated_utc": _now_iso(),
        }

    target_cache = cache if cache is not None else _cache
    with _LOCK:
        cached = target_cache.get(model_id)
        if cached is not None and cached.expires_at > _now():
            return dict(cached.payload)

    ps_payload = _fetch_ollama_ps(fetch=ps_fetcher)
    if ps_payload is None:
        payload = {
            "ram_mb": None,
            "vram_mb": None,
            "cpu_percent": None,
            "loaded": False,
            "last_updated_utc": _now_iso(),
        }
    else:
        payload = _ollama_resources_for(model_id, ps_payload, cpu_provider=cpu_provider)

    with _LOCK:
        target_cache[model_id] = _CachedRuntime(
            expires_at=_now() + _CACHE_TTL_SECONDS,
            payload=dict(payload),
        )

    return payload


def reset_cache() -> None:
    """Clear the module-level cache (used by tests)."""
    with _LOCK:
        _cache.clear()


__all__ = ["get_runtime_resources", "reset_cache"]
