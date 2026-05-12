"""Tests for local API app startup and network guard."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from brain.local_api.deps import ensure_local_client
from brain.local_api.server import app_factory, build_app
from brain.local_api.state import LocalApiRuntime


def _build_runtime(tmp_path):
    return LocalApiRuntime.build(root=tmp_path / "runtime", model_cache_path=tmp_path / "cache")


def test_build_app_exposes_core_endpoints(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    app = build_app(runtime=runtime, local_only=True)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    readiness = client.get("/readiness")
    assert readiness.status_code == 200
    payload = readiness.json()
    assert payload["status"] in {"ok", "degraded"}
    assert "model_hub" in payload["checks"]


def test_app_factory_alias_is_compatible(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    app = app_factory(runtime=runtime, local_only=False)
    assert isinstance(app, object)
    client = TestClient(app)
    assert client.get("/health").status_code == 200


def _request_with_host(host: str, *, local_only: bool = True) -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "query_string": b"",
        "scheme": "http",
        "server": (host, 80),
        "client": (host, 1234),
        "app": types.SimpleNamespace(state=types.SimpleNamespace(local_only=local_only)),
    }
    return Request(scope)


def test_local_only_guard_allows_loopback_and_blocks_remote():
    ensure_local_client(_request_with_host("127.0.0.1"))
    ensure_local_client(_request_with_host("testclient"))
    with pytest.raises(HTTPException):
        ensure_local_client(_request_with_host("8.8.8.8"))
