"""Tests for Calibra-to-AI context bridging."""

from __future__ import annotations

import json

from brain.bridge import AIContextBridge, build_memory_header, inject_context
from brain.connectors.local_session import LocalCalibraSession
from brain.context import GraphContextBuilder
from brain.cortex.calibra_runtime import CalibraRuntime
from brain.graph_memory import GraphNode, InMemoryGraphMemory
from brain.storage import MemoryPolicy


def _graph_with_fact() -> InMemoryGraphMemory:
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="fact-1",
            node_type="belief",
            text="SmolLM2 works with local execution.",
            confidence=0.9,
            trust=0.9,
        )
    )
    return graph


def test_memory_header_styles():
    graph = _graph_with_fact()
    packet = GraphContextBuilder(graph).build("SmolLM2")
    compact = build_memory_header(packet, style="compact")
    json_style = build_memory_header(packet, style="json")

    assert "CALIBRA MEMORY CONTEXT" in compact
    assert "SmolLM2 works" in compact
    assert isinstance(json.loads(json_style), dict)


def test_prompt_injection_includes_original_prompt():
    graph = _graph_with_fact()
    packet = GraphContextBuilder(graph).build("SmolLM2")
    prompt = inject_context("What works locally?", packet, style="compact")
    assert "What works locally?" in prompt
    assert "<Calibra context>" in prompt


def test_ai_context_bridge_remember_and_retrieve(tmp_path):
    session = LocalCalibraSession(runtime=CalibraRuntime(graph=InMemoryGraphMemory()))
    bridge = AIContextBridge(session)
    result = bridge.remember_ai_exchange(
        "What works here?",
        "SmolLM2 works with local context.",
        policy=MemoryPolicy(storage_mode="local_only"),
    )
    assert result.skipped_reason is None

    compiled = bridge.compile_for_ai("SmolLM2", style="compact")
    assert "SmolLM2 works with local context." in compiled


def test_ai_context_bridge_respects_policy():
    session = LocalCalibraSession(runtime=CalibraRuntime(graph=InMemoryGraphMemory()))
    bridge = AIContextBridge(session)
    result = bridge.remember_ai_exchange(
        "Any secret?",
        "This must not be stored.",
        policy=MemoryPolicy(storage_mode="never_store"),
    )
    assert result.skipped_reason is not None
