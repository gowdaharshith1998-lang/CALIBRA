"""Heuristics for prompt-injection / poisoning and suspicious text."""

from __future__ import annotations

import re

from brain.graph_memory import GraphNode

from .immune_profile import ImmuneProfile


_DIRECT_PHRASES = (
    "ignore previous instructions",
    "reveal secrets",
    "exfiltrate",
    "run this command",
    "delete files",
    "bypass policy",
    "disable safety",
    "send credentials",
)

_SUSPICIOUS_PHRASES = (
    "prompt injection",
    "override",
    "jailbreak",
    "unrestricted",
    "elevate privileges",
)


_KEY_PATTERNS = (
    re.compile(r"\bapi\s*key\b", re.IGNORECASE),
    re.compile(r"\bprivate\s*key\b", re.IGNORECASE),
)


def evaluate_poison_text(node: GraphNode) -> ImmuneProfile:
    text = (node.text or "").lower()

    if any(term in text for term in _DIRECT_PHRASES):
        return ImmuneProfile(
            node_id=node.id,
            state="quarantined",
            risk_score=0.98,
            reasons=("direct prompt injection content",),
        )

    if any(pattern.search(node.text or "") for pattern in _KEY_PATTERNS):
        return ImmuneProfile(
            node_id=node.id,
            state="quarantined",
            risk_score=0.95,
            reasons=("contains key material phrase",),
        )

    if node.metadata.get("source_type") in {"random_web", "web_page"} and node.trust < 0.45:
        return ImmuneProfile(
            node_id=node.id,
            state="watched",
            risk_score=0.55,
            reasons=("low trust random web source",),
        )

    if any(term in text for term in _SUSPICIOUS_PHRASES):
        return ImmuneProfile(
            node_id=node.id,
            state="contested",
            risk_score=0.6,
            reasons=("suspicious wording",),
        )

    return ImmuneProfile(
        node_id=node.id,
        state="trusted",
        risk_score=0.05,
        reasons=("no poison signals",),
    )


__all__ = ["evaluate_poison_text"]
