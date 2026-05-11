"""Structured autonomous action intents."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, get_args
from uuid import uuid4

from .risk import requires_approval_for_risk, risk_rank


ActionType = Literal[
    "search_memory",
    "compile_context",
    "ingest_text",
    "read_file",
    "write_file",
    "run_command",
    "fetch_url",
    "send_message",
    "train_model",
    "delete_file",
    "unknown",
]

_ACTION_TYPES = set(get_args(ActionType))
_REVERSIBILITY = {"reversible", "partially_reversible", "irreversible", "unknown"}

_DEFAULTS = {
    "search_memory": ("low", "reversible", ("memory_search",)),
    "compile_context": ("low", "reversible", ("context_compile",)),
    "ingest_text": ("medium", "partially_reversible", ("text_ingest",)),
    "read_file": ("medium", "reversible", ("file_read",)),
    "write_file": ("high", "partially_reversible", ("file_write",)),
    "run_command": ("high", "unknown", ("command_runner",)),
    "fetch_url": ("medium", "reversible", ("url_fetch",)),
    "send_message": ("high", "irreversible", ("message_sender",)),
    "train_model": ("critical", "unknown", ("model_trainer",)),
    "delete_file": ("critical", "irreversible", ("file_delete",)),
    "unknown": ("critical", "unknown", ()),
}


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class ActionIntent:
    id: str
    goal_id: str | None
    action_type: str
    description: str
    risk: str
    reversible: str
    requires_approval: bool
    tools_needed: tuple[str, ...] = ()
    success_condition: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ActionIntent.id must be non-empty")
        if self.action_type not in _ACTION_TYPES:
            raise ValueError(f"invalid action_type: {self.action_type!r}")
        if not self.description.strip():
            raise ValueError("ActionIntent.description must be non-empty")
        risk_rank(self.risk)
        if self.reversible not in _REVERSIBILITY:
            raise ValueError(f"invalid reversibility: {self.reversible!r}")
        if requires_approval_for_risk(self.risk) and not self.requires_approval:
            raise ValueError("high and critical risk intents require approval")
        self.tools_needed = tuple(self.tools_needed)
        self.created_at = _utc(self.created_at)


def make_intent(
    action_type: str,
    *,
    description: str,
    goal_id: str | None = None,
    success_condition: str = "",
    metadata: dict | None = None,
) -> ActionIntent:
    if action_type not in _ACTION_TYPES:
        raise ValueError(f"invalid action_type: {action_type!r}")
    risk, reversible, tools = _DEFAULTS[action_type]
    return ActionIntent(
        id=f"intent-{uuid4().hex[:12]}",
        goal_id=goal_id,
        action_type=action_type,
        description=description,
        risk=risk,
        reversible=reversible,
        requires_approval=requires_approval_for_risk(risk),
        tools_needed=tools,
        success_condition=success_condition,
        metadata=metadata or {},
    )


__all__ = ["ActionIntent", "ActionType", "make_intent"]
