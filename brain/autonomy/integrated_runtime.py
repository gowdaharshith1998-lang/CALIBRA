"""Integrated plan-only autonomy over memory, skills, and immune checks."""

from __future__ import annotations

from dataclasses import dataclass

from brain.connectors import LocalCalibraSession
from brain.context import ContextPacket
from brain.graph_memory import GraphNode
from brain.immune import ImmuneProfile
from brain.immune.poison_guard import evaluate_poison_text
from brain.skills import Skill, SkillMatch, TriggerMatcher

from .mission_runtime import MissionPlanResult, PlanOnlyMissionRuntime


@dataclass
class IntegratedAutonomyResult:
    mission_result: MissionPlanResult
    context_packet: ContextPacket
    skill_matches: tuple[SkillMatch, ...]
    immune_profiles: tuple[ImmuneProfile, ...]
    recommended_mode: str


class IntegratedAutonomyRuntime:
    def __init__(
        self,
        session: LocalCalibraSession,
        mission_runtime: PlanOnlyMissionRuntime | None = None,
        matcher: TriggerMatcher | None = None,
    ) -> None:
        self.session = session
        self.mission_runtime = mission_runtime or PlanOnlyMissionRuntime()
        self.matcher = matcher or TriggerMatcher()

    def plan_with_memory(
        self,
        user_goal: str,
        *,
        skills: list[Skill] | None = None,
    ) -> IntegratedAutonomyResult:
        context_packet = self.session.search_memory(user_goal)
        skill_matches = tuple(self.matcher.match(user_goal, skills or []))
        immune_profiles = tuple(self._immune_profiles(context_packet))
        mission_result = self.mission_runtime.plan(user_goal, context=context_packet)
        recommended_mode = self._recommended_mode(mission_result, skill_matches)
        return IntegratedAutonomyResult(
            mission_result=mission_result,
            context_packet=context_packet,
            skill_matches=skill_matches,
            immune_profiles=immune_profiles,
            recommended_mode=recommended_mode,
        )

    def _immune_profiles(self, context_packet: ContextPacket) -> list[ImmuneProfile]:
        profiles: list[ImmuneProfile] = []
        graph = self.session.runtime.graph
        for fact in context_packet.facts:
            node = graph.get_node(fact.node_id)
            if node is None:
                node = GraphNode(
                    id=fact.node_id,
                    node_type="belief",
                    text=fact.text,
                    confidence=fact.confidence,
                    trust=fact.trust,
                    freshness=fact.freshness,
                    source_ids=fact.source_ids,
                )
            immune_state = node.metadata.get("immune_state")
            if immune_state in {"quarantined", "contested", "watched", "deprecated"}:
                profiles.append(
                    ImmuneProfile(
                        node_id=node.id,
                        state=immune_state,
                        risk_score=0.95 if immune_state == "quarantined" else 0.65,
                        reasons=(f"memory metadata immune_state={immune_state}",),
                    )
                )
            else:
                profile = evaluate_poison_text(node)
                if profile.state != "trusted":
                    profiles.append(profile)
        return profiles

    def _recommended_mode(
        self,
        mission_result: MissionPlanResult,
        skill_matches: tuple[SkillMatch, ...],
    ) -> str:
        if mission_result.blocked_action_ids:
            return "blocked"
        if mission_result.approval_requests:
            return "approval_required"
        if skill_matches and skill_matches[0].score >= 0.8:
            return "skill_plan"
        return "memory_only"


__all__ = ["IntegratedAutonomyResult", "IntegratedAutonomyRuntime"]
