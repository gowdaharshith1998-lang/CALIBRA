"""Dependency-free claim extraction heuristics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from hashlib import md5
from typing import Any

from .source_document import SourceDocument

_PREFERRED_KEYWORDS = (
    "works",
    "failed",
    "confirmed",
    "error",
    "fixed",
    "passed",
    "decided",
    "prefers",
    "must",
    "should",
)


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class ClaimCandidate:
    id: str
    text: str
    confidence: float
    source_document_id: str
    source_span: tuple[int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_candidates(text: str) -> list[str]:
    blocks: list[str] = []
    for line in text.replace("\r", "").splitlines():
        line = line.strip()
        if not line:
            continue
        for sentence in _SENTENCE_RE.split(line):
            candidate = sentence.strip().strip("-*")
            if candidate:
                blocks.append(candidate)
    return blocks


def _safe_span(document_text: str, candidate: str) -> tuple[int, int] | None:
    index = document_text.lower().find(candidate.lower())
    if index < 0:
        return None
    return index, index + len(candidate)


def extract_claim_candidates(
    document: SourceDocument,
    *,
    max_claims: int = 20,
) -> list[ClaimCandidate]:
    """Extract short deterministic claim candidates from text.

    This v0 heuristic is intentionally strict and cheap:
    it prefers lines/sentences containing known action/completion keywords
    and falls back to plain non-empty text chunks if none match.
    """
    if max_claims <= 0:
        return []

    raw_chunks = _split_candidates(document.text)
    if not raw_chunks:
        return []

    prioritized: list[tuple[bool, int, str, list[str]]] = []
    fallback: list[tuple[bool, int, str, list[str]]] = []

    for chunk_index, chunk in enumerate(raw_chunks):
        lowered = chunk.lower()
        matches = [kw for kw in _PREFERRED_KEYWORDS if kw in lowered]
        if matches:
            prioritized.append((True, chunk_index, chunk, matches))
        else:
            fallback.append((False, chunk_index, chunk, matches))

    ordered = prioritized + fallback
    claims: list[ClaimCandidate] = []

    for _, chunk_index, chunk, matches in ordered[:max_claims]:
        hit_count = len(matches)
        confidence = 0.35 + (0.08 * hit_count) if hit_count else 0.45
        if confidence > 0.95:
            confidence = 0.95
        claim_id = (
            f"claim-{document.id}-{chunk_index}-{md5(chunk.encode('utf-8')).hexdigest()[:12]}"
        )
        span = _safe_span(document.text, chunk)
        claims.append(
            ClaimCandidate(
                id=claim_id,
                text=chunk.strip(),
                confidence=confidence,
                source_document_id=document.id,
                source_span=span,
                metadata={"chunk_index": chunk_index, "keyword_hits": matches},
            )
        )
    return claims
