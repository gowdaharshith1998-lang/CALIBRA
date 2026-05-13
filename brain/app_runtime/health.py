"""Health status bundle."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HealthReport:
    status: str
    checks: tuple[str, ...] = ()

    def is_ok(self) -> bool:
        return self.status == "ok"
