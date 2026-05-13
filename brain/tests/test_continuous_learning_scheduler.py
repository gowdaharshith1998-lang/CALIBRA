"""Phase 43 learning scheduler checks."""

from __future__ import annotations

from brain.continuous_learning.scheduler import JobSpec, default_jobs, run_jobs


def test_default_scheduler_keeps_raw_jobs_disabled():
    jobs = default_jobs()
    raw_job = next(job for job in jobs if job.kind == "raw_parameter_update")
    assert not raw_job.enabled


def test_scheduler_runs_enabled_jobs_in_order():
    receipts = run_jobs()
    assert receipts
    assert all(item.status == "completed" for item in receipts)
    ids = [item.job_id for item in receipts]
    assert ids == sorted(ids)


def test_job_receipt_records_outcome():
    jobs = (JobSpec("memory_quality_review", True, 5), JobSpec("dream_cycle", True, 1))
    receipts = run_jobs(jobs)

    assert len(receipts) == 2
    assert all(item.outcome.endswith(":completed") for item in receipts)
