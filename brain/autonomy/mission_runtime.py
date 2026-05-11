"""Plan-only autonomy runtime."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from brain.context import ContextPacket

from .approval import ApprovalLedger, ApprovalRequest
from .autonomy_log import AutonomyLog, AutonomyLogEvent
from .mission import Mission
from .planner import MissionPlanner
from .policy_gate import PolicyDecision, PolicyGate
from .tool_registry import ToolRegistry


@dataclass
class MissionPlanResult:
    mission: Mission
    policy_decisions: tuple[PolicyDecision, ...]
    approval_requests: tuple[ApprovalRequest, ...]
    blocked_action_ids: tuple[str, ...]
    allowed_action_ids: tuple[str, ...]


class PlanOnlyMissionRuntime:
    def __init__(
        self,
        planner: MissionPlanner | None = None,
        policy_gate: PolicyGate | None = None,
        approval_ledger: ApprovalLedger | None = None,
        autonomy_log: AutonomyLog | None = None,
    ) -> None:
        self.planner = planner or MissionPlanner()
        self.policy_gate = policy_gate or PolicyGate(ToolRegistry.with_defaults())
        self.approval_ledger = approval_ledger or ApprovalLedger()
        self.autonomy_log = autonomy_log or AutonomyLog()

    def plan(
        self, user_goal: str, *, context: ContextPacket | None = None
    ) -> MissionPlanResult:
        mission = self.planner.plan(user_goal, context=context)
        decisions: list[PolicyDecision] = []
        approvals: list[ApprovalRequest] = []
        blocked: list[str] = []
        allowed: list[str] = []

        for action in mission.planned_actions:
            decision = self.policy_gate.evaluate(action.intent)
            decisions.append(decision)
            if decision.blocked:
                action.status = "blocked"
                blocked.append(action.id)
            elif decision.requires_approval:
                action.status = "requires_approval"
                request = ApprovalRequest(
                    id=f"approval-{uuid4().hex[:12]}",
                    intent_id=action.intent.id,
                    reason=decision.reasons[0],
                    risk=action.intent.risk,
                )
                self.approval_ledger.add(request)
                approvals.append(request)
            elif decision.allowed:
                allowed.append(action.id)

        self.autonomy_log.append(
            AutonomyLogEvent(
                id=f"log-{uuid4().hex[:12]}",
                event_type="mission_planned",
                summary=f"planned mission {mission.id}",
                metadata={
                    "blocked_count": len(blocked),
                    "approval_count": len(approvals),
                    "allowed_count": len(allowed),
                },
            )
        )

        return MissionPlanResult(
            mission=mission,
            policy_decisions=tuple(decisions),
            approval_requests=tuple(approvals),
            blocked_action_ids=tuple(blocked),
            allowed_action_ids=tuple(allowed),
        )


__all__ = ["MissionPlanResult", "PlanOnlyMissionRuntime"]
