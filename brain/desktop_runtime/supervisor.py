"""High-level start/stop/status wrappers for the local service."""

from __future__ import annotations

from .desktop_report import DesktopRuntimeReport
from .service_config import ServiceConfig
from .startup import _pid_is_alive, start_runtime_api, stop_runtime_api
from .vault_paths import build_paths


def serve(
    *,
    config: ServiceConfig | None = None,
    dry_run: bool | None = None,
) -> dict:
    resolved = config or ServiceConfig()
    paths = build_paths(resolved.runtime_root_path)
    return start_runtime_api(
        resolved, paths, dry_run=bool(dry_run if dry_run is not None else resolved.dry_run)
    )


def stop(config: ServiceConfig | None = None) -> bool:
    resolved = config or ServiceConfig()
    paths = build_paths(resolved.runtime_root_path)
    return stop_runtime_api(paths)


def status(config: ServiceConfig | None = None) -> dict:
    resolved = config or ServiceConfig()
    paths = build_paths(resolved.runtime_root_path)
    if not paths.pid_file.exists() or not paths.port_file.exists():
        return DesktopRuntimeReport(
            status="stopped", pid=None, port=None, host=None, running=False
        ).as_dict()

    pid = None
    port = None
    try:
        pid = int(paths.pid_file.read_text(encoding="utf-8").strip())
        port_text = paths.port_file.read_text(encoding="utf-8").strip()
        port = int(port_text)
    except ValueError:
        return DesktopRuntimeReport(
            status="degraded", pid=None, port=None, host=resolved.host, running=False
        ).as_dict()

    if pid <= 0:
        return DesktopRuntimeReport(
            status="simulated", pid=pid, port=port, host=resolved.host, running=True
        ).as_dict()

    if not _pid_is_alive(pid):
        for target in (paths.pid_file, paths.port_file, paths.meta_file):
            target.unlink(missing_ok=True)
        return DesktopRuntimeReport(
            status="stopped", pid=pid, port=port, host=resolved.host, running=False
        ).as_dict()

    if port is None:
        return DesktopRuntimeReport(
            status="degraded", pid=pid, port=None, host=resolved.host, running=False
        ).as_dict()
    return DesktopRuntimeReport(
        status="running", pid=pid, port=port, host=resolved.host, running=True
    ).as_dict()
