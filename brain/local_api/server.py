"""FastAPI app factory for the Calibra local API."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from typing import Callable
import uvicorn

from .deps import ensure_local_client
from .routes_chat import router as chat_router
from .routes_health import router as health_router
from .routes_memory import router as memory_router
from .routes_models import router as model_router
from .state import LocalApiRuntime, load_runtime


def _include_api_routers(app: FastAPI) -> None:
    app.include_router(health_router)
    app.include_router(model_router)
    app.include_router(chat_router)
    app.include_router(memory_router)

    from .routes_automation import router as automation_router
    from .routes_security import router as security_router
    from .routes_learning import router as learning_router
    from .routes_settings import router as settings_router
    from .routes_skills import router as skill_router

    app.include_router(automation_router)
    app.include_router(security_router)
    app.include_router(learning_router)
    app.include_router(settings_router)
    app.include_router(skill_router)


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
    root: Path | str | None = None,
    model_cache_path: Path | str | None = None,
    local_only: bool = True,
    title: str = "Calibra Local API",
) -> FastAPI:
    app = FastAPI(title=title)
    app.state.runtime = runtime if runtime is not None else load_runtime(root=root, model_cache_path=model_cache_path)
    _add_local_only_middleware(app, local_only)
    _include_api_routers(app)
    return app


def create_app(*, runtime: LocalApiRuntime | None = None, local_only: bool = True) -> FastAPI:
    return build_app(runtime=runtime, local_only=local_only)


def app_factory(*, runtime: LocalApiRuntime | None = None, local_only: bool = True) -> FastAPI:
    """Backward-compatible alias used by older launch code."""
    return build_app(runtime=runtime, local_only=local_only)


def run(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    root: Path | str | None = None,
    model_cache_path: Path | str | None = None,
    local_only: bool = True,
) -> None:
    app = build_app(
        runtime=None,
        root=root,
        model_cache_path=model_cache_path,
        local_only=local_only,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


def serve_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.local_api.server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-cache-path", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--public", action="store_true", help="Disable local-only network guard")
    args = parser.parse_args(argv)

    run(
        host=args.host,
        port=args.port,
        root=args.root,
        model_cache_path=args.model_cache_path,
        local_only=not args.public,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_cli())
