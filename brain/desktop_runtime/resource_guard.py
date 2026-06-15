"""Resource guardrails for the Calibra desktop runtime."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, Thread

import psutil


@dataclass(frozen=True)
class MemorySnapshot:
    pid: int
    rss_mb: float
    limit_mb: int


class MemoryLimitExceeded(RuntimeError):
    """Raised when a runtime process exceeds its configured memory budget."""


def _rss_mb(process: psutil.Process) -> float:
    try:
        return process.memory_info().rss / (1024 * 1024)
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        return 0.0


def current_process_snapshot(*, limit_mb: int, include_children: bool = True) -> MemorySnapshot:
    process = psutil.Process(os.getpid())
    total_mb = _rss_mb(process)
    if include_children:
        for child in process.children(recursive=True):
            total_mb += _rss_mb(child)
    return MemorySnapshot(pid=process.pid, rss_mb=total_mb, limit_mb=limit_mb)


def enforce_memory_limit(snapshot: MemorySnapshot, *, label: str = "calibra-api") -> None:
    if snapshot.limit_mb <= 0:
        return
    if snapshot.rss_mb > snapshot.limit_mb:
        raise MemoryLimitExceeded(
            f"{label} exceeded memory limit: {snapshot.rss_mb:.1f} MB used, "
            f"{snapshot.limit_mb} MB allowed"
        )


def _exit_on_memory_limit(exc: MemoryLimitExceeded) -> None:
    print(f"calibra resource guard: {exc}", file=sys.stderr, flush=True)
    os._exit(137)


class MemoryWatchdog:
    def __init__(
        self,
        *,
        limit_mb: int,
        interval_s: float,
        label: str,
        on_exceeded: Callable[[MemoryLimitExceeded], None] | None = None,
    ) -> None:
        self.limit_mb = limit_mb
        self.interval_s = max(interval_s, 0.1)
        self.label = label
        self.on_exceeded = on_exceeded or _exit_on_memory_limit
        self._stop = Event()
        self._thread = Thread(target=self._run, name=f"{label}-memory-watchdog", daemon=True)

    def start(self) -> MemoryWatchdog:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            snapshot = current_process_snapshot(limit_mb=self.limit_mb)
            try:
                enforce_memory_limit(snapshot, label=self.label)
            except MemoryLimitExceeded as exc:
                self.on_exceeded(exc)
                return


def start_memory_watchdog(
    *,
    limit_mb: int,
    interval_s: float = 2.0,
    label: str = "calibra-api",
) -> MemoryWatchdog | None:
    if limit_mb <= 0:
        return None
    return MemoryWatchdog(limit_mb=limit_mb, interval_s=interval_s, label=label).start()
