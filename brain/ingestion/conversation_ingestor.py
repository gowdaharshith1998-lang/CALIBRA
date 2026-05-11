"""Conversation-to-document ingestion."""

from __future__ import annotations

from hashlib import sha1
from datetime import datetime, timezone
from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from .graph_writer import IngestionResult, write_document_to_graph
from .source_document import SourceDocument


def _normalize_messages(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "user")).strip()
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def ingest_conversation(
    messages: list[dict[str, str]],
    graph: InMemoryGraphMemory,
    *,
    policy: MemoryPolicy | None = None,
) -> IngestionResult:
    text = _normalize_messages(messages)
    if not text:
        raise ValueError("conversation messages contain no text")

    digest = sha1(text.encode("utf-8")).hexdigest()[:12]
    document = SourceDocument(
        id=f"conversation-{digest}",
        source_type="conversation",
        text=text,
        created_at=datetime.now(timezone.utc),
        metadata={
            "message_count": len([m for m in messages if isinstance(m, dict) and m.get("content")]),
            "source": "conversation_ingestor",
        },
    )
    return write_document_to_graph(document, graph, policy=policy)
