"""Approval requests for guarded autonomous actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .risk import risk_rank


_STATUSES = {"pending", "approved", "rejected"}


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class ApprovalRequest:
    id: str
    intent_id: str
    reason: str
    risk: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "pending"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ApprovalRequest.id must be non-empty")
        if not self.intent_id.strip():
            raise ValueError("ApprovalRequest.intent_id must be non-empty")
        if not self.reason.strip():
            raise ValueError("ApprovalRequest.reason must be non-empty")
        risk_rank(self.risk)
        if self.status not in _STATUSES:
            raise ValueError(f"invalid approval status: {self.status!r}")
        self.created_at = _utc(self.created_at)


class ApprovalLedger:
    def __init__(self) -> None:
        self._requests: dict[str, ApprovalRequest] = {}

    def add(self, request: ApprovalRequest) -> ApprovalRequest:
        self._requests[request.id] = request
        return request

    def approve(self, request_id: str) -> ApprovalRequest:
        request = self._require(request_id)
        request.status = "approved"
        return request

    def reject(self, request_id: str) -> ApprovalRequest:
        request = self._require(request_id)
        request.status = "rejected"
        return request

    def get(self, request_id: str) -> ApprovalRequest | None:
        return self._requests.get(request_id)

    def list(self, status: str | None = None) -> list[ApprovalRequest]:
        requests = list(self._requests.values())
        if status is None:
            return requests
        return [request for request in requests if request.status == status]

    def _require(self, request_id: str) -> ApprovalRequest:
        request = self.get(request_id)
        if request is None:
            raise KeyError(request_id)
        return request


__all__ = ["ApprovalLedger", "ApprovalRequest"]
