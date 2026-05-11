"""Deterministic V0 mission planner."""

from __future__ import annotations

from uuid import uuid4

from brain.context import ContextPacket

from .action import PlannedAction
from .goal import Goal
from .intent import make_intent
from .mission import Mission


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms)


class MissionPlanner:
    def plan(
        self, user_goal: str, *, context: ContextPacket | None = None
    ) -> Mission:
        root = Goal(
            id=f"goal-{uuid4().hex[:12]}",
            title=user_goal,
            description=user_goal,
            metadata={"context_fact_count": len(context.facts) if context else 0},
        )
        intents = self._intents_for_goal(user_goal, root.id)
        actions = tuple(
            PlannedAction(
                id=f"action-{index + 1}",
                intent=intent,
                status="blocked" if intent.risk == "critical" else "planned",
            )
            for index, intent in enumerate(intents)
        )
        return Mission(
            id=f"mission-{uuid4().hex[:12]}",
            root_goal=root,
            goals=(root,),
            planned_actions=actions,
        )

    def _intents_for_goal(self, user_goal: str, goal_id: str):
        text = user_goal.lower()
        if _has_any(text, ("train", "fine-tune", "finetune")):
            return [
                make_intent(
                    "train_model",
                    goal_id=goal_id,
                    description="blocked model training request",
                    metadata={"blocked_by_default": True},
                )
            ]
        if _has_any(text, ("delete", "remove file")):
            return [
                make_intent(
                    "delete_file",
                    goal_id=goal_id,
                    description="blocked file deletion request",
                    metadata={"blocked_by_default": True},
                )
            ]
        if _has_any(text, ("write file", "write_file", "modify file")):
            return [make_intent("write_file", goal_id=goal_id, description="write file")]
        if _has_any(text, ("remember", "store", "memory")):
            return [
                make_intent(
                    "ingest_text",
                    goal_id=goal_id,
                    description="store user-provided memory",
                )
            ]
        if _has_any(text, ("research", "paper", "github", "read")):
            return [
                make_intent("search_memory", goal_id=goal_id, description="search memory"),
                make_intent("fetch_url", goal_id=goal_id, description="read-only research fetch"),
                make_intent(
                    "compile_context", goal_id=goal_id, description="compile research context"
                ),
            ]
        if _has_any(text, ("fix", "debug", "test")):
            return [
                make_intent(
                    "compile_context", goal_id=goal_id, description="compile debug context"
                ),
                make_intent(
                    "search_memory",
                    goal_id=goal_id,
                    description="plan-only skill lookup",
                    metadata={"plan_only": True},
                ),
            ]
        if _has_any(text, ("summarize", "context")):
            return [
                make_intent("search_memory", goal_id=goal_id, description="search memory"),
                make_intent(
                    "compile_context", goal_id=goal_id, description="compile context"
                ),
            ]
        return [
            make_intent("search_memory", goal_id=goal_id, description="search memory"),
            make_intent("compile_context", goal_id=goal_id, description="compile context"),
        ]


__all__ = ["MissionPlanner"]
