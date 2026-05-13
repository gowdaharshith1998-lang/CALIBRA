"""Critic repairs unsupported claims conservatively."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CriticResult:
    repaired: str
    unchanged: str
    edits: tuple[str, ...]


def _strip_repeated_sentences(text: str) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for sentence in [item.strip() for item in text.replace("\n", " ").split(".") if item.strip()]:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        parts.append(sentence.strip())
    return ". ".join(parts) + ("." if parts else "")


def repair(draft: str, verify_result: object | None = None) -> CriticResult:
    unsupported = getattr(verify_result, "unsupported", ()) if verify_result is not None else ()
    cleaned = _strip_repeated_sentences(draft)

    edits: list[str] = []
    reduced = cleaned
    for item in unsupported:
        if item in reduced:
            reduced = reduced.replace(item, "")
            edits.append(f"removed_unsupported:{item[:36]}")

    reduced = _strip_repeated_sentences(reduced)
    reduced = reduced.replace("  ", " ").strip()
    reduced = reduced if reduced else cleaned
    return CriticResult(
        repaired=reduced,
        unchanged=draft,
        edits=tuple(edits),
    )
