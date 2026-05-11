"""Local session API for a pre-constructed Calibra runtime."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5
from datetime import datetime, timezone

from brain.cortex.calibra_runtime import CalibraResponse, CalibraRuntime
from brain.context import ContextPacket, GraphContextBuilder
from brain.ingestion import SourceDocument, IngestionResult, write_document_to_graph
from brain.storage import LocalVault, MemoryPolicy


def _document_id(prefix: str, text: str) -> str:
    digest = md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


@dataclass
class LocalCalibraSession:
    """Glue object exposing runtime + persistence methods."""

    runtime: CalibraRuntime
    vault: LocalVault | None = None

    def ask(self, query: str) -> CalibraResponse:
        return self.runtime.ask(query)

    def remember_text(
        self,
        text: str,
        source_type: str = "manual_note",
        policy: MemoryPolicy | None = None,
    ) -> IngestionResult:
        doc = SourceDocument(
            id=_document_id("manual", text),
            source_type=source_type,
            text=text,
            created_at=datetime.now(timezone.utc),
        )
        return write_document_to_graph(doc, self.runtime.graph, policy=policy)

    def search_memory(self, query: str, limit: int = 8) -> ContextPacket:
        builder = self.runtime.context_builder
        if builder is None:
            builder = GraphContextBuilder(self.runtime.graph)
        return builder.build(query, limit=limit)

    def save(self) -> None:
        if self.vault is None:
            return
        self.vault.save_graph(self.runtime.graph)
        if self.runtime.evolution_log is not None:
            self.vault.save_evolution_log(self.runtime.evolution_log)
