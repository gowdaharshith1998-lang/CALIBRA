"""Frozen snapshot of workspace broadcast variables."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class WorkspaceState:
    current_focus_belief_id: str | None = None
    current_query: str | None = None
    current_uncertainty: float = 0.0
    goal_id: str | None = None
    timestamp: float = field(default_factory=time.time)
