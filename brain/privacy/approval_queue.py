"""In-memory approval queue for memory policy escalations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from brain.storage import MemoryPolicy

ApprovalState = Literal["pending", "approved", "rejected"]


@dataclass
class MemoryApprovalItem:
    id: str
    text: str
    proposed_policy: MemoryPolicy
    created_at: datetime
    source_type: str
    reason: str
    status: ApprovalState = "pending"


class ApprovalQueue:
    def __init__(self) -> None:
        self._items: dict[str, MemoryApprovalItem] = {}

    def add(self, item: MemoryApprovalItem) -> None:
        self._items[item.id] = item

    def list(self, status: ApprovalState | None = None) -> list[MemoryApprovalItem]:
        if status is None:
            return list(self._items.values())
        return [item for item in self._items.values() if item.status == status]

    def approve(self, item_id: str, storage_mode: str | None = None) -> MemoryApprovalItem | None:
        item = self._items.get(item_id)
        if item is None:
            return None
        item.status = "approved"
        item.proposed_policy.user_approved = True
        if storage_mode is not None:
            item.proposed_policy.storage_mode = storage_mode
        return item

    def reject(self, item_id: str) -> MemoryApprovalItem | None:
        item = self._items.get(item_id)
        if item is None:
            return None
        item.status = "rejected"
        return item
