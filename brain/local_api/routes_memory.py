"""Memory management routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from brain.heartbeat.runtime import node_snapshot
from brain.product_api import build_memory_summary

from .deps import runtime_dep
from .schemas import MemoryIngestFileRequest, MemoryIngestTextRequest, MemoryRememberRequest
from .state import LocalApiRuntime

router = APIRouter(prefix="/memory", tags=["memory"])


@router.get("/summary")
def memory_summary(runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    graph_summary = build_memory_summary(runtime.life_runtime.graph)
    status = runtime.life_runtime.status()
    return {
        "model_status": status._asdict()
        if hasattr(status, "_asdict")
        else {
            "node_count": status.node_count,
            "edge_count": status.edge_count,
            "belief_count": status.belief_count,
            "evidence_count": status.evidence_count,
            "active_model_id": status.active_model_id,
        },
        "graph": graph_summary,
        "tools": {
            "tool_count": status.tool_count,
        },
    }


@router.post("/remember")
def remember(
    payload: MemoryRememberRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    result = runtime.life_runtime.remember(payload.text)
    return {
        "document_id": result.document_id,
        "evidence_node_id": result.evidence_node_id,
        "claim_node_ids": result.claim_node_ids,
        "edge_ids": result.edge_ids,
        "skipped_reason": result.skipped_reason,
    }


@router.get("/{memory_id}")
def memory_detail(memory_id: str, runtime: LocalApiRuntime = Depends(runtime_dep)) -> dict:
    node = runtime.life_runtime.graph.get_node(memory_id)
    if node is None:
        return {"id": memory_id, "found": False}
    payload = node_snapshot(node)
    payload["found"] = True
    return payload


@router.post("/ingest-text")
def ingest_text(
    payload: MemoryIngestTextRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    result = runtime.life_runtime.ingest_text(payload.title, payload.text)
    return {
        "document_id": result.document_id,
        "evidence_node_id": result.evidence_node_id,
        "claim_node_ids": result.claim_node_ids,
        "edge_ids": result.edge_ids,
        "skipped_reason": result.skipped_reason,
    }


@router.post("/ingest-file")
def ingest_file(
    payload: MemoryIngestFileRequest, runtime: LocalApiRuntime = Depends(runtime_dep)
) -> dict:
    result = runtime.life_runtime.ingest_file(payload.path)
    return {
        "source_id": result.source_id,
        "document_id": result.document_id,
        "evidence_node_id": result.evidence_node_id,
        "claim_node_ids": result.claim_node_ids,
        "edge_ids": result.edge_ids,
        "skipped_reason": result.skipped_reason,
    }
