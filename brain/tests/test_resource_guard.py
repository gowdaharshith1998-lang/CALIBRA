"""Tests for desktop runtime resource guards."""

from __future__ import annotations

import pytest

from brain.desktop_runtime.resource_guard import (
    MemoryLimitExceeded,
    MemorySnapshot,
    enforce_memory_limit,
)


def test_enforce_memory_limit_allows_usage_below_limit() -> None:
    snapshot = MemorySnapshot(pid=123, rss_mb=256.0, limit_mb=512)

    enforce_memory_limit(snapshot)


def test_enforce_memory_limit_raises_when_usage_exceeds_limit() -> None:
    snapshot = MemorySnapshot(pid=123, rss_mb=513.0, limit_mb=512)

    with pytest.raises(MemoryLimitExceeded, match="calibra-api exceeded memory limit"):
        enforce_memory_limit(snapshot, label="calibra-api")
