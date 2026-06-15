"""Phase 5.8 — periodic queue compaction tests (6 cases).

Names match docs/specs/PHASES_5_2_5_5_5_7_5_8_6_3_7_0_SPEC.md exactly.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from brain.mcp.extraction_queue import (
    CompactionReport,
    ExtractionQueue,
    QueueItem,
)


def _write_items(path: Path, items: list[QueueItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(asdict(it)) + "\n")


def _now() -> float:
    return time.time()


def _old(days: float) -> float:
    return _now() - days * 86400.0


def test_compact_keeps_pending_regardless_of_age(tmp_path):
    q = ExtractionQueue(tmp_path / "q.jsonl")
    items = [
        QueueItem("ancient pending", "project", _old(30), "/p", status="pending"),
        QueueItem("recent pending", "project", _now(), "/p", status="pending"),
    ]
    _write_items(q.path, items)
    report = q.compact(retain_days=7.0)
    assert report.items_before == 2
    assert report.items_after == 2
    assert report.items_dropped == 0


def test_compact_drops_old_drained_markers(tmp_path):
    q = ExtractionQueue(tmp_path / "q.jsonl")
    items = [
        QueueItem("old drained", "project", _old(30), "/p", status="drained"),
        QueueItem("old failed", "project", _old(15), "/p", status="failed"),
        QueueItem("pending", "project", _now(), "/p", status="pending"),
    ]
    _write_items(q.path, items)
    report = q.compact(retain_days=7.0)
    assert report.items_dropped == 2
    assert report.items_after == 1
    survivors = q._read_items()
    assert len(survivors) == 1
    assert survivors[0].status == "pending"


def test_compact_keeps_recent_drained_markers(tmp_path):
    q = ExtractionQueue(tmp_path / "q.jsonl")
    items = [
        QueueItem("recent drained", "project", _old(2), "/p", status="drained"),
        QueueItem("recent failed", "project", _old(1), "/p", status="failed"),
    ]
    _write_items(q.path, items)
    report = q.compact(retain_days=7.0)
    assert report.items_dropped == 0
    assert report.items_after == 2


def test_compact_atomic_under_simulated_crash(tmp_path, monkeypatch):
    """If os.replace fails mid-compact, the original file must be intact."""
    q = ExtractionQueue(tmp_path / "q.jsonl")
    items = [
        QueueItem("a", "project", _now(), "/p", status="pending"),
        QueueItem("b", "project", _old(30), "/p", status="drained"),
    ]
    _write_items(q.path, items)
    original_bytes = q.path.read_bytes()

    real_replace = os.replace

    def boom(src, dst):  # noqa: ARG001
        raise OSError("simulated crash")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError):
        q.compact(retain_days=7.0)

    monkeypatch.setattr("os.replace", real_replace)
    # Original file unchanged.
    assert q.path.read_bytes() == original_bytes
    # No leftover tempfile.
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".queue.compact.")]
    assert leftovers == []


def test_compact_returns_correct_report(tmp_path):
    q = ExtractionQueue(tmp_path / "q.jsonl")
    items = [
        QueueItem("p1", "project", _now(), "/p", status="pending"),
        QueueItem("d_old", "project", _old(30), "/p", status="drained"),
        QueueItem("d_recent", "project", _old(1), "/p", status="drained"),
        QueueItem("f_old", "project", _old(30), "/p", status="failed"),
    ]
    _write_items(q.path, items)
    report = q.compact(retain_days=7.0)
    assert isinstance(report, CompactionReport)
    assert report.items_before == 4
    assert report.items_after == 2
    assert report.items_dropped == 2
    assert report.bytes_before > report.bytes_after
    assert report.bytes_before > 0


def test_compact_handles_empty_queue(tmp_path):
    q = ExtractionQueue(tmp_path / "q.jsonl")
    # File doesn't exist yet.
    report = q.compact(retain_days=7.0)
    assert report.items_before == 0
    assert report.items_after == 0
    assert report.items_dropped == 0
    assert report.bytes_before == 0
    assert report.bytes_after == 0
