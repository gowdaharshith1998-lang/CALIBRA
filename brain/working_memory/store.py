"""In-process working memory store (Phase 5.11)."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from brain.working_memory.decay import decay_activation, elapsed_minutes

if TYPE_CHECKING:
    from brain.mcp.tools import CalibraTools


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class WorkingMemoryItem:
    item_id: str
    content: str
    activation: float
    created_at: datetime
    last_accessed_at: datetime
    activation_clock: float  # unix time when ``activation`` was last valid
    related_belief_ids: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class WorkingMemory:
    """Bounded short-term store (~7 items default, Miller 1956; Cowan 2001 refinement)."""

    def __init__(
        self,
        *,
        capacity: int | None = None,
        half_life_minutes: float | None = None,
    ) -> None:
        env_cap = os.environ.get("CALIBRA_WM_CAPACITY")
        if capacity is not None:
            raw_cap = capacity
        elif env_cap is not None:
            raw_cap = int(env_cap.strip())
        else:
            raw_cap = 7
        self.capacity = max(1, int(raw_cap))
        env_hl = os.environ.get("CALIBRA_WM_HALF_LIFE_MIN")
        if half_life_minutes is not None:
            self.half_life_minutes = float(half_life_minutes)
        elif env_hl is not None:
            self.half_life_minutes = float(env_hl)
        else:
            self.half_life_minutes = 10.0
        self._items: dict[str, WorkingMemoryItem] = {}

    def _apply_decay(self, it: WorkingMemoryItem, *, now: float | None = None) -> None:
        now_t = time.time() if now is None else now
        mins = max(0.0, (now_t - it.activation_clock) / 60.0)
        it.activation = decay_activation(
            it.activation,
            elapsed_minutes=mins,
            half_life_minutes=self.half_life_minutes,
        )
        it.activation_clock = now_t

    def add(
        self,
        content: str,
        related_belief_ids: Optional[list[str]] = None,
    ) -> str:
        rid = related_belief_ids or []
        iid = str(uuid.uuid4())
        now_ts = time.time()
        it = WorkingMemoryItem(
            item_id=iid,
            content=content,
            activation=1.0,
            created_at=_utcnow(),
            last_accessed_at=_utcnow(),
            activation_clock=now_ts,
            related_belief_ids=list(rid),
            metadata={},
        )
        if len(self._items) >= self.capacity:
            self._evict_for_insert()
        self._items[iid] = it
        return iid

    def _evict_for_insert(self) -> None:
        items = list(self._items.values())
        if not items:
            return
        pool = [x for x in items if x.activation <= 0.9 + 1e-9]
        if not pool:
            pool = items
        victim = min(pool, key=lambda x: x.activation)
        del self._items[victim.item_id]

    def access(self, item_id: str) -> Optional[WorkingMemoryItem]:
        it = self._items.get(item_id)
        if it is None:
            return None
        self._apply_decay(it)
        it.activation = 1.0
        it.last_accessed_at = _utcnow()
        it.activation_clock = time.time()
        return it

    def list_active(self, threshold: float = 0.1) -> list[WorkingMemoryItem]:
        out: list[WorkingMemoryItem] = []
        for it in list(self._items.values()):
            self._apply_decay(it)
            if it.activation >= threshold:
                out.append(it)
        out.sort(key=lambda x: x.activation, reverse=True)
        return out

    def consolidate_to_long_term(
        self,
        item_id: str,
        tools: "CalibraTools",
        *,
        hint: str = "working_memory_promotion",
    ) -> str:
        it = self._items.get(item_id)
        if it is None:
            raise KeyError(item_id)
        # Promote text as a categorical observation on project scope
        text = it.content.strip()
        if not text:
            raise ValueError("empty working memory item")
        r = tools.observe(hint, text, scope="project")
        name = r.get("belief", hint)
        del self._items[item_id]
        return str(name)

    def gc(self, threshold: float = 0.01) -> int:
        to_drop = [iid for iid, it in self._items.items() if it.activation < threshold]
        for iid in to_drop:
            del self._items[iid]
        return len(to_drop)
