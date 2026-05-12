"""Shutdown helpers for local runtime service."""

from __future__ import annotations

from .service_config import ServiceConfig
from .startup import stop_runtime_api
from .vault_paths import RuntimePaths


def stop_service(config: ServiceConfig, paths: RuntimePaths) -> bool:
    del config
    return stop_runtime_api(paths)

