"""MockExtractor — returns pre-canned triples regardless of input.

For unit tests and pipeline scaffolding. Construct with the triples you
want it to return; .extract() ignores its `text` argument entirely.
"""

from __future__ import annotations
from typing import Optional

from brain.extraction.base import Extractor, Triple


class MockExtractor(Extractor):
    """Returns a fixed list of triples on every extract() call."""

    def __init__(self, triples: Optional[list[Triple]] = None):
        self._triples: list[Triple] = list(triples) if triples else []

    def extract(self, text: str) -> list[Triple]:
        return list(self._triples)

    def set_triples(self, triples: list[Triple]) -> None:
        self._triples = list(triples)
