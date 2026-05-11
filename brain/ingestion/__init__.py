"""Ingestion surface for importing documents into graph memory."""

from .claim_extractor import ClaimCandidate, extract_claim_candidates
from .conversation_ingestor import ingest_conversation
from .evidence_linker import build_evidence_graph
from .graph_writer import IngestionResult, write_document_to_graph
from .source_document import SourceDocument
from .terminal_log_ingestor import ingest_terminal_log

__all__ = [
    "ClaimCandidate",
    "SourceDocument",
    "IngestionResult",
    "build_evidence_graph",
    "extract_claim_candidates",
    "ingest_conversation",
    "ingest_terminal_log",
    "write_document_to_graph",
]
