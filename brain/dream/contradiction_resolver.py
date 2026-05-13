"""Detect and report contradictions."""

from __future__ import annotations

import re

_NEGATIVE_MARKERS = {
    "not",
    "no",
    "non",
    "never",
    "without",
    "dis",
    "anti",
}


def _normalize(node_id: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", node_id.lower().strip())
    return normalized.strip("_")


def _tokenize(node_id: str) -> tuple[str, ...]:
    return tuple(token for token in _normalize(node_id).split("_") if token)


def _remove_prefix_markers(tokens: tuple[str, ...]) -> tuple[str, ...]:
    if not tokens:
        return tokens
    if tokens[0] in _NEGATIVE_MARKERS:
        return tokens[1:]
    return tokens


def _remove_suffix_markers(tokens: tuple[str, ...]) -> tuple[str, ...]:
    if not tokens:
        return tokens
    if tokens[-1] in _NEGATIVE_MARKERS:
        return tokens[:-1]
    return tokens


def _opposite_candidates(node_id: str) -> tuple[str, ...]:
    tokens = _tokenize(node_id)
    if not tokens:
        return ()

    no_neg = _remove_prefix_markers(_remove_suffix_markers(tokens))
    if not no_neg:
        return ()
    core = "_".join(no_neg)

    candidates: set[str] = set()
    for marker in sorted(_NEGATIVE_MARKERS):
        candidates.add(f"{marker}_{core}")
        candidates.add(f"{core}_{marker}")

    base = "_".join(tokens)
    if base.startswith("not_"):
        candidates.add(base[len("not_") :])
    if base.endswith("_not"):
        candidates.add(base[: -len("_not")])
    if base.startswith("no_"):
        candidates.add(base[len("no_") :])
    if base.endswith("_no"):
        candidates.add(base[: -len("_no")])

    return tuple(sorted(candidates))


def _contradiction_score(left: str, right: str) -> float:
    if right in _opposite_candidates(left):
        return 1.0

    left_tokens = _tokenize(left)
    right_tokens = _tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0

    left_core = _remove_prefix_markers(_remove_suffix_markers(left_tokens))
    right_core = _remove_prefix_markers(_remove_suffix_markers(right_tokens))
    if left_core == right_core and left_tokens != right_tokens:
        return 0.75

    return 0.0


def resolve_contradictions(node_ids: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Return deterministic, disjoint node pairs that likely contradict each other."""
    if len(node_ids) < 2:
        return ()

    ordered = tuple(sorted(set(node_ids)))
    used: set[str] = set()
    pairs: list[tuple[str, str]] = []

    for left_index, left in enumerate(ordered):
        if left in used:
            continue

        best_score = 0.0
        match: str | None = None
        for right in ordered[left_index + 1 :]:
            if right in used:
                continue
            score = _contradiction_score(left, right)
            if score <= 0.0:
                continue
            if score > best_score:
                best_score = score
                match = right
            if score == 1.0:
                break

        if match is None:
            continue
        pairs.append((left, match))
        used.add(left)
        used.add(match)

    return tuple(pairs)
