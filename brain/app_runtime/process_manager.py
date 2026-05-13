"""Lightweight process manager used by application-runtime smoke tests."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class ProcessRecord:
    """Minimal metadata for a managed runtime process."""

    name: str
    command: tuple[str, ...]
    status: str
    pid: int
    dry_run: bool
    started_at_utc: datetime
    return_code: int | None = None
    error: str | None = None


_LOCK = threading.Lock()
_START_SEQUENCE = 0
_ACTIVE: dict[str, subprocess.Popen[Any] | None] = {}
_REGISTRY: dict[str, ProcessRecord] = {}
_KNOWN_SERVICE_COMMANDS: dict[str, tuple[str, ...]] = {}


def _next_pid() -> int:
    global _START_SEQUENCE
    with _LOCK:
        _START_SEQUENCE += 1
        return _START_SEQUENCE


def start_process(
    name: str,
    *,
    command: tuple[str, ...] | None = None,
    dry_run: bool = True,
    cwd: str | None = None,
) -> str:
    """Start or simulate a service process.

    The implementation is deterministic and safe by default. When ``dry_run`` is true,
    no subprocess is created and a simulated process record is tracked.
    """
    if not name.strip():
        raise ValueError("name must be non-empty")

    resolved_command = command
    if resolved_command is None:
        resolved_command = _KNOWN_SERVICE_COMMANDS.get(name)
        if resolved_command is None:
            if dry_run:
                resolved_command = ()
            else:
                raise ValueError(f"unknown service '{name}', provide an explicit command")

    if not dry_run and not resolved_command:
        raise ValueError("non-dry-run start requires a concrete command")

    started_at = datetime.now(timezone.utc)

    proc: subprocess.Popen[Any] | None = None
    pid = _next_pid()
    if not dry_run:
        proc = subprocess.Popen(list(resolved_command), cwd=cwd)
        pid = proc.pid

    with _LOCK:
        if name in _ACTIVE:
            _stop_active(name)
        _ACTIVE[name] = proc
        _REGISTRY[name] = ProcessRecord(
            name=name,
            command=tuple(resolved_command),
            status="running" if not dry_run else "simulated",
            pid=pid,
            dry_run=dry_run,
            started_at_utc=started_at,
        )

    return f"started:{name}"


def stop_process(name: str) -> bool:
    """Stop a managed process and remove it from the registries."""
    record = None
    proc: subprocess.Popen[Any] | None
    with _LOCK:
        proc = _ACTIVE.pop(name, None)
        record = _REGISTRY.pop(name, None)

    if proc is None:
        return record is not None

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)

    return True


def process_status(name: str) -> ProcessRecord | None:
    """Return the current process record for ``name`` if tracked."""
    with _LOCK:
        return _REGISTRY.get(name)


def list_processes() -> tuple[str, ...]:
    """Return all managed process names in deterministic order."""
    with _LOCK:
        return tuple(sorted(_REGISTRY))


def _stop_active(name: str) -> None:
    proc = _ACTIVE.pop(name, None)
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


__all__ = [
    "ProcessRecord",
    "list_processes",
    "process_status",
    "start_process",
    "stop_process",
]
