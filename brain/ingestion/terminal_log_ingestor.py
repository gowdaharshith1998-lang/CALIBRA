"""Terminal-log-to-document ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha1

from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from .graph_writer import IngestionResult, write_document_to_graph
from .source_document import SourceDocument


def ingest_terminal_log(
    text: str,
    graph: InMemoryGraphMemory,
    *,
    policy: MemoryPolicy | None = None,
) -> IngestionResult:
    text = text.strip()
    if not text:
        raise ValueError("terminal log text must not be empty")

    document = SourceDocument(
        id=f"terminal_log-{sha1(text.encode('utf-8')).hexdigest()[:12]}",
        source_type="terminal_log",
        text=text,
        created_at=datetime.now(timezone.utc),
        metadata={
            "ingest_source": "local_terminal_log",
            "source": "terminal_log_ingestor",
        },
    )
    return write_document_to_graph(document, graph, policy=policy)
