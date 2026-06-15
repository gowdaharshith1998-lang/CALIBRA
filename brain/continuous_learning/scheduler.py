"""Deterministic learning scheduler."""

from __future__ import annotations

from dataclasses import dataclass

from .learning_receipt import LearningReceipt


@dataclass(frozen=True)
class JobSpec:
    kind: str
    enabled: bool
    order: int


def default_jobs() -> tuple[JobSpec, ...]:
    return (
        JobSpec("memory_quality_review", True, 1),
        JobSpec("dream_cycle", True, 2),
        JobSpec("skill_refinement", True, 3),
        JobSpec("trusted_dataset_export", True, 4),
        JobSpec("adapter_dry_run", True, 5),
        JobSpec("eval_gate_run", True, 6),
        JobSpec("raw_parameter_update", False, 7),
    )


def _execute_job(kind: str) -> str:
    return f"{kind}:completed"


def run_jobs(jobs: tuple[JobSpec, ...] | None = None) -> tuple[LearningReceipt, ...]:
    chosen = tuple(
        sorted(
            jobs if jobs is not None else default_jobs(), key=lambda item: (item.kind, item.order)
        )
    )
    receipts: list[LearningReceipt] = []

    for _index, job in enumerate(chosen, start=1):
        if not job.enabled:
            continue
        receipts.append(
            LearningReceipt(
                job_id=f"{job.kind}",
                status="completed",
                outcome=_execute_job(job.kind),
            )
        )

    return tuple(receipts)
