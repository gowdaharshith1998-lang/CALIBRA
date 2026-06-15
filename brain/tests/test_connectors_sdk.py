"""Tests for SDK and session-level connector APIs."""

from __future__ import annotations

import json

from brain.connectors import Calibra
from brain.connectors.tool_protocol import (
    MemoryWriteRequest,
    MemoryWriteResponse,
)
from brain.cortex.calibra_runtime import CalibraResponse


def test_calibra_local_round_trip_and_context(tmp_path):
    brain = Calibra.local(vault_path=str(tmp_path / "vault"))
    result = brain.remember(
        "SmolLM2 works locally.", source_type="terminal_log", storage_mode="local_only"
    )
    assert result.skipped_reason is None
    assert result.document_id
    response = brain.ask("What works locally?")
    assert isinstance(response, CalibraResponse)

    packet = brain.context("SmolLM2")
    assert any("smollm2" in fact.text.lower() for fact in packet.facts)

    brain.save()
    reloaded = Calibra.local(vault_path=str(tmp_path / "vault"))
    reloaded_packet = reloaded.context("SmolLM2")
    assert any("smollm2" in fact.text.lower() for fact in reloaded_packet.facts)


def test_tool_protocol_serialization_round_trip():
    request = MemoryWriteRequest(text="A project must pass.")
    response = MemoryWriteResponse(
        document_id="doc-1",
        evidence_node_id="evid-1",
        claim_node_ids=("claim-1",),
        edge_ids=("edge-1",),
    )

    request_payload = json.dumps(request.to_dict())
    response_payload = json.dumps(response.to_dict())
    assert request_payload and response_payload
    parsed = json.loads(response_payload)
    assert parsed["document_id"] == "doc-1"
