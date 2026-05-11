"""Serialize/deserialize skills into graph nodes."""

from __future__ import annotations

from dataclasses import asdict

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory

from .skill import Skill


def skill_to_graph_node(skill: Skill) -> GraphNode:
    node = GraphNode(
        id=skill.id,
        node_type="skill",
        text=(f"{skill.name}. {skill.description}. " + ". ".join(skill.procedure))[:500],
        confidence=skill.reliability,
        source_ids=skill.source_event_ids,
        metadata={
            "skill": {
                **asdict(skill),
            },
        },
        trust=min(1.0, 0.4 + (0.4 * skill.reliability)),
    )
    return node


def graph_node_to_skill(node: GraphNode) -> Skill:
    payload = node.metadata.get("skill")
    if isinstance(payload, dict):
        return Skill(**payload)

    # Fallback reconstruction from raw text.
    return Skill(
        id=node.id,
        name=node.text.split(".")[0][:80],
        description=node.text,
        triggers=("skill",),
        procedure=(),
    )


def write_skill_to_graph(skill: Skill, graph: InMemoryGraphMemory) -> GraphNode:
    node = skill_to_graph_node(skill)
    graph.add_node(node)

    for source_id in skill.graph_node_ids:
        if graph.get_node(source_id) is None:
            continue
        edge = GraphEdge(
            id=f"skill-src-{skill.id}-to-{source_id}",
            source_id=source_id,
            target_id=node.id,
            edge_type="used_by_skill",
        )
        graph.add_edge(edge)

    return node


__all__ = ["graph_node_to_skill", "skill_to_graph_node", "write_skill_to_graph"]
