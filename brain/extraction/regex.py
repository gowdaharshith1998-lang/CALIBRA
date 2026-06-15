"""RegexExtractor — deterministic pattern-based extraction.

A small, intentionally limited extractor for testing and for users who
want byte-deterministic behavior. Handles patterns that come up
frequently in natural conversation:

  "I am X"           → (user, is_a, X)
  "My name is X"     → (user, name, X)
  "X is Y"           → (X, is_a, Y)
  "X likes Y"        → (X, likes, Y)
  "X works at Y"     → (X, works_at, Y)
  "X lives in Y"     → (X, lives_in, Y)

This is NOT meant to be a general-purpose extractor. It's a deterministic
floor — when the LLM adapters are wired in 5.1b, RegexExtractor remains
useful for high-precision patterns and as a fast pre-filter.
"""

from __future__ import annotations

import re

from brain.extraction.base import Extractor, Triple

# Confidence levels — tuned by hand. Tight regex patterns get high
# confidence; looser ones get lower.
CONF_FIRST_PERSON = 0.95  # "I am X" / "My name is X" — very tight
CONF_TIGHT = 0.85  # "X works at Y" / "X lives in Y"
CONF_LOOSE = 0.70  # "X is Y" — many false positives in real text


# Patterns are ordered specifically so first-person matches happen BEFORE
# the generic "X is Y" pattern catches the same sentence.
_PATTERNS = [
    # First-person identity
    (
        re.compile(r"\bmy name is ([A-Z][\w'-]*(?:\s[A-Z][\w'-]*)?)", re.IGNORECASE),
        "user",
        "name",
        CONF_FIRST_PERSON,
    ),
    (
        re.compile(r"\bi am (?:a |an |the )?([\w\s'-]+?)(?:[.,;!?]|$)", re.IGNORECASE),
        "user",
        "is_a",
        CONF_FIRST_PERSON,
    ),
    # Third-person tight patterns
    (
        re.compile(r"\b([\w'-]+) works at ([\w\s&'-]+?)(?:[.,;!?]|$)", re.IGNORECASE),
        None,
        "works_at",
        CONF_TIGHT,
    ),
    (
        re.compile(r"\b([\w'-]+) lives in ([\w\s'-]+?)(?:[.,;!?]|$)", re.IGNORECASE),
        None,
        "lives_in",
        CONF_TIGHT,
    ),
    (
        re.compile(r"\b([\w'-]+) likes ([\w\s'-]+?)(?:[.,;!?]|$)", re.IGNORECASE),
        None,
        "likes",
        CONF_TIGHT,
    ),
    # Loose generic
    (
        re.compile(r"\b([\w'-]+) is (?:a |an |the )?([\w\s'-]+?)(?:[.,;!?]|$)", re.IGNORECASE),
        None,
        "is_a",
        CONF_LOOSE,
    ),
]


class RegexExtractor(Extractor):
    """Extracts triples from a small set of deterministic patterns."""

    def extract(self, text: str) -> list[Triple]:
        if not text or not text.strip():
            return []

        triples: list[Triple] = []
        seen: set[tuple[str, str, str]] = set()

        for regex, fixed_subject, predicate, conf in _PATTERNS:
            for match in regex.finditer(text):
                groups = match.groups()
                if fixed_subject is not None:
                    subject = fixed_subject
                    obj = groups[0].strip()
                else:
                    subject = groups[0].strip()
                    obj = groups[1].strip()

                if not subject or not obj:
                    continue

                # Skip if first-person sentence triggered something — don't
                # re-match the same words under a different pattern.
                if subject.lower() == "i":
                    continue

                key = (subject.lower(), predicate, obj.lower())
                if key in seen:
                    continue
                seen.add(key)

                triples.append(
                    Triple(
                        subject=subject,
                        predicate=predicate,
                        object=obj,
                        confidence=conf,
                        source_text=text,
                    )
                )

        return triples
