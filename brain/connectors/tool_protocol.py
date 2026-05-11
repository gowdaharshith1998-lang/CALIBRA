"""Simple tool-style request and response models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemorySearchRequest:
    query: str
    limit: int = 8

    def to_dict(self) -> dict:
        return {"query": self.query, "limit": self.limit}

    @classmethod
    def from_dict(cls, payload: dict) -> "MemorySearchRequest":
        return cls(query=payload["query"], limit=int(payload.get("limit", 8)))


@dataclass
class MemorySearchResponse:
    query: str
    facts: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    rationale: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "facts": list(self.facts),
            "warnings": list(self.warnings),
            "missing": list(self.missing),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "MemorySearchResponse":
        return cls(
            query=payload["query"],
            facts=tuple(payload.get("facts", ())),
            warnings=tuple(payload.get("warnings", ())),
            missing=tuple(payload.get("missing", ())),
            rationale=payload.get("rationale", ""),
        )


@dataclass
class MemoryWriteRequest:
    text: str
    source_type: str = "manual_note"
    storage_mode: str = "local_only"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source_type": self.source_type,
            "storage_mode": self.storage_mode,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "MemoryWriteRequest":
        return cls(
            text=payload["text"],
            source_type=payload.get("source_type", "manual_note"),
            storage_mode=payload.get("storage_mode", "local_only"),
        )


@dataclass
class MemoryWriteResponse:
    document_id: str
    evidence_node_id: str
    claim_node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    skipped_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "evidence_node_id": self.evidence_node_id,
            "claim_node_ids": list(self.claim_node_ids),
            "edge_ids": list(self.edge_ids),
            "skipped_reason": self.skipped_reason,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "MemoryWriteResponse":
        return cls(
            document_id=payload["document_id"],
            evidence_node_id=payload["evidence_node_id"],
            claim_node_ids=tuple(payload.get("claim_node_ids", ())),
            edge_ids=tuple(payload.get("edge_ids", ())),
            skipped_reason=payload.get("skipped_reason"),
        )


@dataclass
class ContextCompileRequest:
    query: str
    limit: int = 8
    style: str = "compact"

    def to_dict(self) -> dict:
        return {"query": self.query, "limit": self.limit, "style": self.style}

    @classmethod
    def from_dict(cls, payload: dict) -> "ContextCompileRequest":
        return cls(
            query=payload["query"],
            limit=int(payload.get("limit", 8)),
            style=payload.get("style", "compact"),
        )


@dataclass
class ContextCompileResponse:
    query: str
    prompt: str

    def to_dict(self) -> dict:
        return {"query": self.query, "prompt": self.prompt}

    @classmethod
    def from_dict(cls, payload: dict) -> "ContextCompileResponse":
        return cls(query=payload["query"], prompt=payload["prompt"])
