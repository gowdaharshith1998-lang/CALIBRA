"""Runtime status summaries for desktop service supervisor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DesktopRuntimeReport:
    status: str
    pid: int | None
    port: int | None
    host: str | None
    running: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "pid": self.pid,
            "port": self.port,
            "host": self.host,
            "running": self.running,
        }

