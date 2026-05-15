"""Tests for skill invocation recording and the /skills/metrics endpoint."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain.local_api.server import build_app
from brain.skill_runtime.invocations import (
    InvocationRecord,
    SkillInvocationRecorder,
    fetch_metrics,
)


def test_recorder_creates_table_on_first_use(tmp_path: Path) -> None:
    db = tmp_path / "calibra.sqlite"
    recorder = SkillInvocationRecorder(db_path=db)
    recorder.record(
        InvocationRecord(
            skill_id="memory-quality-check",
            invoked_at_utc=datetime.now(timezone.utc).isoformat(),
            duration_ms=12,
            outcome="success",
        )
    )

    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute("SELECT skill_id, outcome FROM skill_invocations").fetchall()
    finally:
        conn.close()
    assert rows == [("memory-quality-check", "success")]


def test_recorder_captures_success_via_context_manager(tmp_path: Path) -> None:
    db = tmp_path / "calibra.sqlite"
    recorder = SkillInvocationRecorder(db_path=db)
    with recorder.time_and_record("graph-evidence-synthesis", trigger_text="hello"):
        pass

    metrics = fetch_metrics(db)
    assert metrics["summary"]["total_invocations_24h"] == 1
    assert metrics["summary"]["overall_success_rate"] == 1.0
    [entry] = metrics["skills"]
    assert entry["skill_id"] == "graph-evidence-synthesis"
    assert entry["invocations_total"] == 1
    assert entry["success_rate"] == 1.0


def test_recorder_captures_error_with_error_type(tmp_path: Path) -> None:
    db = tmp_path / "calibra.sqlite"
    recorder = SkillInvocationRecorder(db_path=db)
    with pytest.raises(ValueError):
        with recorder.time_and_record("policy-safe-automation"):
            raise ValueError("policy rejected")

    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute(
            "SELECT outcome, error_type FROM skill_invocations"
        ).fetchone()
    finally:
        conn.close()
    assert row == ("error", "ValueError")


def test_recorder_supports_blocked_outcome(tmp_path: Path) -> None:
    db = tmp_path / "calibra.sqlite"
    recorder = SkillInvocationRecorder(db_path=db)
    with recorder.time_and_record("policy-safe-automation") as ctx:
        ctx.outcome = "blocked"
        ctx.error_type = "PolicyGate"

    metrics = fetch_metrics(db)
    [entry] = metrics["skills"]
    assert entry["invocations_total"] == 1
    assert entry["success_rate"] == 0.0


def test_fetch_metrics_returns_empty_when_db_missing(tmp_path: Path) -> None:
    db = tmp_path / "missing.sqlite"
    metrics = fetch_metrics(db)
    assert metrics == {
        "skills": [],
        "summary": {"total_invocations_24h": 0, "overall_success_rate": None},
    }


def test_metrics_endpoint_shape_with_seeded_data(tmp_path: Path) -> None:
    db = tmp_path / "calibra.sqlite"
    recorder = SkillInvocationRecorder(db_path=db)
    now = datetime.now(timezone.utc).isoformat()
    recorder.record(
        InvocationRecord(
            skill_id="memory-quality-check",
            invoked_at_utc=now,
            duration_ms=10,
            outcome="success",
        )
    )
    recorder.record(
        InvocationRecord(
            skill_id="memory-quality-check",
            invoked_at_utc=now,
            duration_ms=20,
            outcome="error",
            error_type="RuntimeError",
        )
    )

    app = build_app(local_only=False, root=tmp_path, heartbeat_enabled=False)
    client = TestClient(app)
    response = client.get("/skills/metrics", headers={"Accept": "application/json"})
    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store, private"
    assert response.headers.get("vary") == "Accept"

    data = response.json()
    assert "skills" in data
    assert "summary" in data
    by_id = {entry["skill_id"]: entry for entry in data["skills"]}
    assert by_id["memory-quality-check"]["invocations_total"] == 2
    assert by_id["memory-quality-check"]["success_rate"] == 0.5
    assert data["summary"]["total_invocations_24h"] == 2


def test_metrics_endpoint_shows_never_invoked_for_default_skills(tmp_path: Path) -> None:
    app = build_app(local_only=False, root=tmp_path, heartbeat_enabled=False)
    client = TestClient(app)
    response = client.get("/skills/metrics", headers={"Accept": "application/json"})
    assert response.status_code == 200
    data = response.json()
    by_id = {entry["skill_id"]: entry for entry in data["skills"]}
    assert "memory-quality-check" in by_id
    assert by_id["memory-quality-check"]["invocations_total"] == 0
    assert by_id["memory-quality-check"]["success_rate"] is None
    assert by_id["memory-quality-check"]["last_invoked_utc"] is None
