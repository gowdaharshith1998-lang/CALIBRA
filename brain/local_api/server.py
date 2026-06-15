"""FastAPI app factory for the Calibra local API."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

# Browsers cache by URL and don't vary on Accept by default. The shim handlers
# below return HTML or JSON for the same URL, so Chrome happily replays a
# cached HTML body for a follow-up `fetch(..., {Accept: 'application/json'})`.
# Vary: Accept tells the cache to keep separate entries; no-store keeps things
# safe for live local-runtime data.
_SHIM_HEADERS = {"Vary": "Accept", "Cache-Control": "no-store, private"}

from brain.heartbeat.runtime import Heartbeat

from .deps import ensure_local_client
from .routes_chat import router as chat_router
from .routes_health import router as health_router
from .routes_memory import router as memory_router
from .routes_memory_stream import router as memory_stream_router
from .routes_models import list_models as list_models_payload
from .routes_models import router as model_router
from .routes_settings import get_settings as get_settings_payload
from .routes_skills import list_skills as list_skills_payload
from .state import LocalApiRuntime, load_runtime


def _include_api_routers(app: FastAPI) -> None:
    app.include_router(health_router)
    app.include_router(model_router)
    app.include_router(chat_router)
    app.include_router(memory_router)
    app.include_router(memory_stream_router)

    from .routes_agents import router as agents_router
    from .routes_automation import router as automation_router
    from .routes_learning import router as learning_router
    from .routes_security import router as security_router
    from .routes_settings import router as settings_router
    from .routes_skills import router as skill_router

    app.include_router(agents_router)
    app.include_router(automation_router)
    app.include_router(security_router)
    app.include_router(learning_router)
    app.include_router(settings_router)
    app.include_router(skill_router)


def _default_frontend_dist() -> Path:
    repo_frontend = Path(__file__).resolve().parents[2] / "apps" / "desktop" / "out"
    if repo_frontend.exists():
        return repo_frontend
    return Path(__file__).resolve().parent / "frontend"


def _frontend_root(frontend_dist: Path | str | None) -> Path | None:
    if frontend_dist is None:
        frontend_dist = _default_frontend_dist()

    frontend_path = Path(frontend_dist)
    if not frontend_path.exists():
        return None

    return frontend_path.resolve()


def _safe_frontend_file(frontend_root: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve()
        resolved.relative_to(frontend_root)
    except ValueError:
        return None
    if resolved.is_file():
        return resolved
    return None


def _frontend_response(
    frontend_root: Path,
    frontend_path: str,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> Response:
    requested = frontend_root / (frontend_path or "index.html")
    candidates = [requested]
    if not requested.suffix:
        candidates.extend((requested.with_suffix(".html"), requested / "index.html"))

    for candidate in candidates:
        safe_candidate = _safe_frontend_file(frontend_root, candidate)
        if safe_candidate is not None:
            return FileResponse(safe_candidate, status_code=status_code, headers=headers)

    not_found = _safe_frontend_file(frontend_root, frontend_root / "404.html")
    if not_found is not None:
        return FileResponse(not_found, status_code=404, headers=headers)
    raise HTTPException(status_code=404, detail="Not found")


def _wants_html(request: Request) -> bool:
    accept = request.headers.get("accept", "").lower()
    return "text/html" in accept and "application/json" not in accept


def _add_frontend_page_shims(app: FastAPI, frontend_dist: Path | str | None) -> None:
    frontend_root = _frontend_root(frontend_dist)
    if frontend_root is None:
        return

    @app.get("/models", include_in_schema=False, response_model=None)
    async def _models_page_or_api(request: Request) -> Response:
        if _wants_html(request):
            return _frontend_response(frontend_root, "models", headers=_SHIM_HEADERS)
        return JSONResponse(content=list_models_payload(app.state.runtime), headers=_SHIM_HEADERS)

    @app.get("/skills", include_in_schema=False, response_model=None)
    async def _skills_page_or_api(request: Request) -> Response:
        if _wants_html(request):
            return _frontend_response(frontend_root, "skills", headers=_SHIM_HEADERS)
        return JSONResponse(content=list_skills_payload(app.state.runtime), headers=_SHIM_HEADERS)

    @app.get("/settings", include_in_schema=False, response_model=None)
    async def _settings_page_or_api(request: Request) -> Response:
        if _wants_html(request):
            return _frontend_response(frontend_root, "settings", headers=_SHIM_HEADERS)
        return JSONResponse(content=get_settings_payload(app.state.runtime), headers=_SHIM_HEADERS)


def _mount_frontend(app: FastAPI, frontend_dist: Path | str | None) -> None:
    frontend_root = _frontend_root(frontend_dist)
    if frontend_root is None:
        return

    @app.get("/{frontend_path:path}", include_in_schema=False, response_model=None)
    async def _serve_frontend(frontend_path: str) -> Response:
        if frontend_path == "favicon.ico":
            return Response(status_code=204)
        return _frontend_response(frontend_root, frontend_path)


def _add_local_only_middleware(app: FastAPI, enabled: bool) -> None:
    app.state.local_only = bool(enabled)
    if not enabled:
        return

    @app.middleware("http")
    async def _guard(request: Request, call_next: Callable) -> Any:
        ensure_local_client(request)
        return await call_next(request)


def build_app(
    *,
    runtime: LocalApiRuntime | None = None,
    heartbeat: Heartbeat | None = None,
    heartbeat_enabled: bool = True,
    root: Path | str | None = None,
    model_cache_path: Path | str | None = None,
    frontend_dist: Path | str | None = None,
    local_only: bool = True,
    title: str = "Calibra Local API",
) -> FastAPI:
    app = FastAPI(title=title)
    app.state.runtime = (
        runtime
        if runtime is not None
        else load_runtime(root=root, model_cache_path=model_cache_path)
    )
    app.state.heartbeat = (
        heartbeat
        if heartbeat is not None
        else (
            Heartbeat(graph_getter=lambda: app.state.runtime.life_runtime.graph)
            if heartbeat_enabled
            else None
        )
    )
    _add_local_only_middleware(app, local_only)
    _add_frontend_page_shims(app, frontend_dist)
    _include_api_routers(app)
    _mount_frontend(app, frontend_dist)

    @app.on_event("startup")
    async def _start_heartbeat() -> None:
        if app.state.heartbeat is not None:
            app.state.heartbeat.start()

    @app.on_event("shutdown")
    async def _stop_heartbeat() -> None:
        if app.state.heartbeat is not None:
            app.state.heartbeat.stop()

    return app


def create_app(*, runtime: LocalApiRuntime | None = None, local_only: bool = True) -> FastAPI:
    return build_app(runtime=runtime, local_only=local_only)


def app_factory(*, runtime: LocalApiRuntime | None = None, local_only: bool = True) -> FastAPI:
    """Backward-compatible alias used by older launch code."""
    return build_app(runtime=runtime, local_only=local_only)


def run(
    *,
    host: str = "127.0.0.1",
    port: int = 7000,
    root: Path | str | None = None,
    model_cache_path: Path | str | None = None,
    local_only: bool = True,
    heartbeat_enabled: bool = True,
) -> None:
    app = build_app(
        runtime=None,
        root=root,
        model_cache_path=model_cache_path,
        local_only=local_only,
        heartbeat_enabled=heartbeat_enabled,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


def serve_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.local_api.server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000)
    parser.add_argument("--model-cache-path", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--public", action="store_true", help="Disable local-only network guard")
    parser.add_argument("--no-heartbeat", action="store_true", help="Disable live memory heartbeat")
    args = parser.parse_args(argv)

    run(
        host=args.host,
        port=args.port,
        root=args.root,
        model_cache_path=args.model_cache_path,
        local_only=not args.public,
        heartbeat_enabled=not args.no_heartbeat,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_cli())
