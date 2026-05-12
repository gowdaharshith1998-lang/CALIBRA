"""Model runner stubs for local model execution lifecycle."""

from __future__ import annotations

import os
from pathlib import Path

from .model_manifest import LocalModelManifest


def is_ready(manifest: LocalModelManifest) -> bool:
    if manifest.status not in {"downloaded", "active"}:
        return False
    if manifest.local_path is None:
        return False
    path = Path(manifest.local_path)
    return path.exists()


def status_report(manifest: LocalModelManifest) -> dict:
    return {
        "model_id": manifest.id,
        "provider": manifest.provider,
        "status": manifest.status,
        "ready": is_ready(manifest),
        "local_path": manifest.local_path,
    }


def mark_active_environment(manifest: LocalModelManifest) -> dict[str, str | bool]:
    return {
        "active_model": manifest.model_id,
        "active": manifest.active,
        "provider": manifest.provider,
        "local": bool(manifest.local_path and Path(manifest.local_path).exists()),
        "pid": str(os.getpid()),
    }

