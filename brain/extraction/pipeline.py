"""pipeline.observe_text — orchestrate Extractor → Triple → network.observe.

Pulls triples out of free text via an Extractor and feeds each one into
a HierarchicalNetwork. Returns an ExtractionResult with a per-triple
record of what happened (accepted vs filtered, plus the network's
ObservationResult per accepted triple).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional, TYPE_CHECKING

from brain.extraction.base import Extractor, Triple

if TYPE_CHECKING:
    from brain.core.hierarchy import HierarchicalNetwork


@dataclass
class ExtractionResult:
    """Outcome of one observe_text() call.

    Attributes:
        text: the raw input text.
        extracted: every triple the extractor returned (pre-threshold).
        accepted: triples that cleared min_confidence and were observed
            into the network.
        rejected: triples filtered out for low confidence (or other reasons).
        observations: list of network ObservationResults for each accepted
            triple, in the same order as `accepted`. May contain None if a
            triple was accepted but the observation step raised cleanly.
        errors: per-triple exceptions that occurred during observation.
    """

    text: str
    extracted: list[Triple] = field(default_factory=list)
    accepted: list[Triple] = field(default_factory=list)
    rejected: list[Triple] = field(default_factory=list)
    observations: list[Any] = field(default_factory=list)
    errors: list[tuple[Triple, str]] = field(default_factory=list)


def _triple_to_hint(triple: Triple) -> str:
    """Derive the routing hint for network.observe from a triple.

    We use "{subject}_{predicate}" as the belief identifier — the routing
    layer in observe() then decides whether to update an existing belief
    or spawn a new one based on embedding similarity.
    """
    return f"{triple.subject}_{triple.predicate}"


def observe_text(
    network: "HierarchicalNetwork",
    text: str,
    extractor: Extractor,
    min_confidence: float = 0.6,
) -> ExtractionResult:
    """Extract triples from text and observe them into the network.

    Args:
        network: the HierarchicalNetwork to update.
        text: free-form input.
        extractor: any Extractor implementation.
        min_confidence: triples below this are rejected and not observed.

    Returns an ExtractionResult capturing every triple, accepted or not,
    plus the per-triple observation outcomes.
    """
    result = ExtractionResult(text=text)
    result.extracted = extractor.extract(text)

    for triple in result.extracted:
        if triple.confidence < min_confidence:
            result.rejected.append(triple)
            continue

        hint = _triple_to_hint(triple)
        try:
            obs_result = network.observe(hint=hint, value=triple.object)
            result.accepted.append(triple)
            result.observations.append(obs_result)
        except Exception as e:  # broad on purpose — pipeline must not crash
            result.errors.append((triple, repr(e)))

    return result
