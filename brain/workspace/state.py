"""Frozen snapshot of workspace broadcast variables."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True, slots=True)
class WorkspaceState:
    current_focus_belief_id: Optional[str] = None
    current_query: Optional[str] = None
    current_uncertainty: float = 0.0
    goal_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
