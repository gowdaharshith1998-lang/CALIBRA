"""Policy evaluation for autonomous action intents."""

from __future__ import annotations

from dataclasses import dataclass

from .intent import ActionIntent
from .risk import risk_rank
from .tool_registry import ToolRegistry


@dataclass
class PolicyDecision:
    intent_id: str
    allowed: bool
    requires_approval: bool
    blocked: bool
    reasons: tuple[str, ...]
    selected_tool: str | None = None


class PolicyGate:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def evaluate(self, intent: ActionIntent) -> PolicyDecision:
        if intent.action_type == "unknown":
            return self._blocked(intent, "unknown action blocked")
        if intent.risk == "critical":
            return self._blocked(intent, "critical action blocked by default")

        tools = self.registry.find_for_action(intent.action_type)
        if not tools:
            return self._blocked(intent, f"no registered tool for {intent.action_type}")

        tool = tools[0]
        if risk_rank(tool.risk) >= risk_rank("critical"):
            return self._blocked(intent, "critical tool blocked by default", tool.name)

        if intent.risk == "high" or tool.requires_approval:
            return PolicyDecision(
                intent_id=intent.id,
                allowed=False,
                requires_approval=True,
                blocked=False,
                reasons=(f"{intent.action_type} requires approval",),
                selected_tool=tool.name,
            )

        if intent.risk == "medium" and not tool.auto_allowed:
            return PolicyDecision(
                intent_id=intent.id,
                allowed=False,
                requires_approval=True,
                blocked=False,
                reasons=(f"{intent.action_type} requires approval",),
                selected_tool=tool.name,
            )

        return PolicyDecision(
            intent_id=intent.id,
            allowed=True,
            requires_approval=False,
            blocked=False,
            reasons=("auto allowed low-risk action",),
            selected_tool=tool.name,
        )

    def _blocked(
        self, intent: ActionIntent, reason: str, selected_tool: str | None = None
    ) -> PolicyDecision:
        return PolicyDecision(
            intent_id=intent.id,
            allowed=False,
            requires_approval=False,
            blocked=True,
            reasons=(reason,),
            selected_tool=selected_tool,
        )


__all__ = ["PolicyDecision", "PolicyGate"]
