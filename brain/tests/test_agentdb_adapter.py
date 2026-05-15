"""Smoke test for AgentDB adapter shell (v0.3.0)."""

from __future__ import annotations

import pytest

from brain.graph_memory.agentdb_adapter import AgentDBAdapter


def test_adapter_is_unavailable_by_default():
    adapter = AgentDBAdapter()
    assert adapter.is_available() is False


def test_real_methods_raise_not_implemented():
    adapter = AgentDBAdapter()
    with pytest.raises(NotImplementedError):
        adapter.index_belief("belief-1", "the sky is blue", [0.1, 0.2, 0.3])
    with pytest.raises(NotImplementedError):
        adapter.search_similar([0.1, 0.2, 0.3], top_k=5)
