"""Verifier for amplifier draft claims."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VerifyResult:
    supported: tuple[str, ...]
    unsupported: tuple[str, ...]
    warnings: tuple[str, ...]


def verify_facts(query: str, facts: tuple[str, ...]) -> VerifyResult:
    supported: list[str] = []
    unsupported: list[str] = []
    token_terms = tuple(tok for tok in query.lower().split() if tok)

    for fact in facts:
        if not fact.strip():
            continue
        lowered = fact.lower()
        if any(term in lowered for term in token_terms):
            supported.append(fact)
        else:
            unsupported.append(fact)

    warnings: list[str] = []
    if not supported:
        warnings.append("No grounded claim directly covers user query terms.")
    if unsupported:
        warnings.append(f"{len(unsupported)} unsupported claim(s) detected.")

    return VerifyResult(
        supported=tuple(supported),
        unsupported=tuple(unsupported),
        warnings=tuple(warnings),
    )
