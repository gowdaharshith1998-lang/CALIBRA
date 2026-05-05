"""Triple dataclass and Extractor base class for Phase 5.1.

A Triple is the atomic unit of extracted knowledge: (subject, predicate, object)
with a self-reported confidence and an optional source-text audit trail.

Triple shape rationale: standard OpenIE / KG-construction practice — see
recent 2025-2026 surveys on LLM triple extraction (e.g., Zhao et al.,
"Triple Extraction with LLMs", 2025) which converged on (s, p, o, score,
source) as the minimum useful schema. We allow the object to be a string,
int, or float because Calibra's belief types span Gaussian (numeric),
Categorical (string), and OpenCategorical (string) values.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union


# Allowed object types — mirrors the value types accepted by Calibra's
# belief.update() methods.
ObjectValue = Union[str, int, float]


@dataclass(slots=True)
class Triple:
    """One extracted (subject, predicate, object) fact with provenance.

    Attributes:
        subject: entity the fact is about (e.g. "user", "Paris").
        predicate: the relation (e.g. "is_a", "likes", "lives_in").
        object: the value — text, number, or category label.
        confidence: extractor's self-reported confidence in [0, 1]. The
            extractor decides what this means; downstream callers gate on
            it via Extractor.extract_with_threshold.
        source_text: the original sentence / span the triple came from,
            kept for audit and debugging. None if not available.
    """

    subject: str
    predicate: str
    object: ObjectValue
    confidence: float
    source_text: Optional[str] = None

    def __post_init__(self):
        if not self.subject:
            raise ValueError("Triple.subject must be a non-empty string")
        if not self.predicate:
            raise ValueError("Triple.predicate must be a non-empty string")
        if self.object is None or self.object == "":
            raise ValueError("Triple.object must be non-empty")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"Triple.confidence must be in [0, 1], got {self.confidence}"
            )


class ExtractionError(RuntimeError):
    """Raised when extraction can't be attempted (binary missing, etc).

    Recoverable failures (timeout, parse error, single-call failure) do
    NOT raise — they return [] and log to ~/.calibra/extraction_errors.log
    so the drainer can move past the queue item.
    """
    pass


class Extractor(ABC):
    """Abstract base for any text-to-triples extractor."""

    @abstractmethod
    def extract(self, text: str) -> list[Triple]:
        """Extract every triple this extractor can find in `text`.

        Returning [] is acceptable — it just means nothing was extracted.
        Implementations MUST NOT raise on empty/whitespace text.
        """
        ...

    def extract_with_threshold(
        self, text: str, min_confidence: float = 0.6
    ) -> list[Triple]:
        """Extract and filter by confidence."""
        return [t for t in self.extract(text) if t.confidence >= min_confidence]
