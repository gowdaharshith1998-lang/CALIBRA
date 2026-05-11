"""Recommendation-only memory compaction actions."""

from __future__ import annotations

from dataclasses import dataclass

from brain.graph_memory import InMemoryGraphMemory

from .duplicate_detector import detect_duplicate_claim_groups
from .weak_claims import detect_weak_claims


_ACTION_ORDER = ("merge_duplicate", "quarantine", "mark_weak", "keep")


@dataclass(frozen=True)
class CompactionAction:
    action: str
    node_ids: tuple[str, ...]
    rationale: str = ""


def compact_memory(graph: InMemoryGraphMemory) -> tuple[CompactionAction, ...]:
    duplicate_groups = detect_duplicate_claim_groups(graph)
    weak_claims = detect_weak_claims(graph)
    weak_by_id = {item.node_id: item.reasons for item in weak_claims}

    handled = set[str]()
    actions: list[CompactionAction] = []

    for group in duplicate_groups:
        canonical = group[0]
        keep = tuple(sorted(group))
        actions.append(
            CompactionAction(
                action="merge_duplicate",
                node_ids=keep,
                rationale=f"canonical={canonical}",
            )
        )
        handled.update(group)

    for node_id, reasons in weak_by_id.items():
        if "no_evidence_edge" in reasons or "low_trust" in reasons:
            action_name = "quarantine"
            rationale = ",".join(sorted(reasons))
        else:
            action_name = "mark_weak"
            rationale = ",".join(sorted(reasons))

        actions.append(
            CompactionAction(
                action=action_name,
                node_ids=(node_id,),
                rationale=rationale,
            )
        )
        handled.add(node_id)

    keep_ids: list[str] = []
    for node in sorted(graph.all_nodes(), key=lambda item: item.id):
        if node.node_type != "belief":
            continue
        if node.id not in handled:
            keep_ids.append(node.id)

    if keep_ids:
        actions.append(CompactionAction(action="keep", node_ids=tuple(sorted(keep_ids))))

    # Deterministic ordering by action and node ids.
    actions.sort(key=lambda item: (_ACTION_ORDER.index(item.action), item.node_ids))

    # Remove duplicates while preserving order.
    deduped: list[CompactionAction] = []
    seen = set[tuple[str, tuple[str, ...]]]()
    for action in actions:
        key = (action.action, action.node_ids)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(action)

    return tuple(deduped)


__all__ = ["CompactionAction", "compact_memory"]
