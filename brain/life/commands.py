"""Command-layer helpers for the life runtime."""

from __future__ import annotations

from collections.abc import Callable

from .runtime import LifeRuntime


def run_status(runtime: LifeRuntime) -> str:
    status = runtime.status()
    return (
        f"nodes={status.node_count} edges={status.edge_count} "
        f"beliefs={status.belief_count} evidence={status.evidence_count} "
        f"model={status.active_model_id or 'none'}"
    )


def run_quality(runtime: LifeRuntime) -> str:
    report = runtime.quality()
    return (
        f"duplicate_groups={len(report.duplicate_groups)} "
        f"weak_nodes={len(report.weak_node_ids)} "
        f"actions={len(report.recommended_actions)}"
    )


def run_synth(runtime: LifeRuntime, query: str) -> str:
    result = runtime.synth(query)
    return result.answer


COMMANDS: dict[str, Callable] = {
    "status": run_status,
    "quality": run_quality,
    "synth": run_synth,
}
