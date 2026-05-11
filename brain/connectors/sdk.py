"""Friendly API for scripts and tests."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from brain.cortex.calibra_runtime import CalibraRuntime
from brain.storage import LocalVault, MemoryPolicy

from .local_session import LocalCalibraSession
from .tool_protocol import (
    ContextCompileResponse,
    ContextCompileRequest,
    MemoryWriteRequest,
    MemoryWriteResponse,
)


@dataclass
class Calibra:
    runtime: CalibraRuntime
    session: LocalCalibraSession
    vault: LocalVault | None

    @classmethod
    def local(cls, vault_path: str | None = None, use_local_model: bool = False) -> "Calibra":
        if use_local_model:
            os.environ["CALIBRA_USE_LOCAL_MODEL"] = "1"
        else:
            os.environ.pop("CALIBRA_USE_LOCAL_MODEL", None)

        root = Path(vault_path or Path.home() / ".calibra" / "vault")
        vault = LocalVault(root)
        graph = vault.load_graph()
        log = vault.load_evolution_log()
        runtime = CalibraRuntime(graph=graph, evolution_log=log)
        session = LocalCalibraSession(runtime=runtime, vault=vault)
        return cls(runtime=runtime, session=session, vault=vault)

    def ask(self, query: str):
        return self.session.ask(query)

    def remember(
        self,
        text: str,
        *,
        source_type: str = "manual_note",
        storage_mode: str = "local_only",
    ) -> MemoryWriteResponse:
        request = MemoryWriteRequest(
            text=text,
            source_type=source_type,
            storage_mode=storage_mode,
        )
        policy = MemoryPolicy(storage_mode=request.storage_mode)
        result = self.session.remember_text(
            request.text,
            source_type=request.source_type,
            policy=policy,
        )
        return MemoryWriteResponse(
            document_id=result.document_id,
            evidence_node_id=result.evidence_node_id,
            claim_node_ids=result.claim_node_ids,
            edge_ids=result.edge_ids,
            skipped_reason=result.skipped_reason,
        )

    def context(self, query: str):
        return self.session.search_memory(query)

    def compile_context(self, query: str, limit: int = 8) -> ContextCompileResponse:
        request = ContextCompileRequest(query=query, limit=limit)
        packet = self.session.search_memory(request.query, limit=request.limit)
        prompt = packet.to_prompt()
        return ContextCompileResponse(query=request.query, prompt=prompt)

    def save(self) -> None:
        self.session.save()
