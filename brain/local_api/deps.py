"""Dependency helpers for local API routes."""

from __future__ import annotations

from __future__ import annotations

import ipaddress
from typing import Any

from fastapi import HTTPException, Request, status

from .state import LocalApiRuntime

_LOCAL_ONLY_HOSTS = {"localhost", "127.0.0.1", "::1", "testclient", "::ffff:127.0.0.1"}


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().lower()
    if normalized in _LOCAL_ONLY_HOSTS:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _extract_client_host(request: Request) -> str | None:
    header = request.headers.get("x-forwarded-for")
    if header:
        return header.split(",")[0].strip()
    if request.client is None:
        return None
    return request.client.host


def get_runtime(request: Request) -> LocalApiRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise RuntimeError("local API runtime is not initialized")
    return runtime


def ensure_local_client(request: Request) -> None:
    enforce_local_only = bool(getattr(request.app.state, "local_only", False))
    if not enforce_local_only:
        return
    client_host = _extract_client_host(request)
    if _is_loopback_host(client_host):
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="local API is configured for local-only access",
    )


def runtime_dep(request: Request) -> LocalApiRuntime:
    return get_runtime(request)


__all__ = ["ensure_local_client", "get_runtime", "runtime_dep"]
