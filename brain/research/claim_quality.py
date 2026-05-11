"""Quality heuristics for research claim candidates."""

from __future__ import annotations

from dataclasses import dataclass


BOILERPLATE_PHRASES = (
    "learn more",
    "click here",
    "read more",
    "avoid use in operations",
    "sign in",
    "log in",
    "subscribe",
    "home",
    "menu",
    "terms",
    "privacy policy",
)

VAGUE_PHRASES = (
    "ai will change everything",
    "super powerful",
    "revolutionary",
    "game changer",
    "best platform",
)

HIGH_VALUE_KEYWORDS = (
    "api",
    "model",
    "inference",
    "latency",
    "benchmark",
    "memory",
    "graph",
    "policy",
    "agent",
    "dataset",
    "source",
    "version",
    "release",
    "error",
    "fix",
    "passed",
    "failed",
    "realtime",
    "training",
    "retrieval",
)


@dataclass(frozen=True)
class ClaimQualityResult:
    text: str
    accepted: bool
    reasons: tuple[str, ...]


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _contains_phrase(text: str, phrase: str) -> bool:
    return f" {_normalize(text)} ".find(f" {phrase} ") >= 0


def _contains_keywords(text: str) -> bool:
    normalized = _normalize(text)
    return any(keyword in normalized for keyword in HIGH_VALUE_KEYWORDS)


def _word_count(text: str) -> int:
    return len([w for w in text.strip().split() if w])


def is_boilerplate(text: str) -> bool:
    normalized = _normalize(text)
    if normalized in {"home", "menu", "terms"}:
        return True

    return any(_contains_phrase(normalized, phrase) for phrase in BOILERPLATE_PHRASES)


def is_vague(text: str) -> bool:
    normalized = _normalize(text)
    return any(vague in normalized for vague in VAGUE_PHRASES)


def is_too_short(text: str) -> bool:
    compact = text.strip()
    return len(compact) < 20 and not _contains_keywords(compact)


def is_factual_sentence(text: str) -> bool:
    return _word_count(text) >= 4


def evaluate_claim_quality(text: str) -> ClaimQualityResult:
    reasons: list[str] = []

    if is_boilerplate(text):
        reasons.append("boilerplate")

    if is_vague(text):
        reasons.append("vague")

    if is_too_short(text):
        reasons.append("too_short")

    if not is_factual_sentence(text):
        reasons.append("not_factual_sentence")

    return ClaimQualityResult(
        text=text,
        accepted=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def filter_claim_texts(claims: list[str]) -> list[str]:
    accepted: list[str] = []
    for claim in claims:
        result = evaluate_claim_quality(claim)
        if result.accepted:
            accepted.append(result.text)
    return accepted


def filter_claim_candidates(candidates) -> list:
    """Keep only claim candidates that pass quality checks.

    Candidates are treated as objects with a ``text`` attribute.
    """

    result = []
    for candidate in candidates:
        if evaluate_claim_quality(candidate.text).accepted:
            result.append(candidate)
    return result


__all__ = [
    "BOILERPLATE_PHRASES",
    "HIGH_VALUE_KEYWORDS",
    "VAGUE_PHRASES",
    "ClaimQualityResult",
    "evaluate_claim_quality",
    "filter_claim_candidates",
    "filter_claim_texts",
    "is_boilerplate",
    "is_factual_sentence",
    "is_too_short",
    "is_vague",
]
