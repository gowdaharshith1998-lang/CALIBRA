"""Report for local model patch experiments."""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class PatchReport:
    enabled: bool
    dry_run: bool
    module: str
    requested: tuple[str, ...]
    blocked: tuple[str, ...]
    created_at: datetime

    def __init__(
        self,
        enabled: bool,
        dry_run: bool,
        module: str,
        requested: tuple[str, ...],
        blocked: tuple[str, ...],
        created_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "dry_run", dry_run)
        object.__setattr__(self, "module", module)
        object.__setattr__(self, "requested", tuple(requested))
        object.__setattr__(self, "blocked", tuple(blocked))
        ts = datetime.now(timezone.utc) if created_at is None else created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "created_at", ts)


def generate_patch_report(module: str, requested: tuple[str, ...], *, enabled: bool = False, dry_run: bool = True) -> PatchReport:
    blocked: list[str] = []
    if not enabled:
        blocked = ["experiment disabled"]
    elif not dry_run:
        blocked = ["direct model patch prohibited by default"]

    return PatchReport(
        enabled=enabled,
        dry_run=dry_run,
        module=module,
        requested=requested,
        blocked=tuple(blocked),
    )
