"""
Belief retrieval — semantic search over Calibra beliefs.

Phase 3b.1. Given a free-form question, find the most semantically
relevant belief(s) in a HierarchicalNetwork using sentence-transformer
embeddings.

This is one half of the calibrated-generation gate. The retriever
identifies *which* belief a question is about; gated_generation.py
(Phase 3b.2) then uses calibrated_query on that belief to decide
how to respond.

Usage:
    from brain.core.hierarchy import HierarchicalNetwork
    from brain.core.belief import Belief
    from brain.llm.belief_retrieval import BeliefRetriever

    net = HierarchicalNetwork()
    net.add_memory(Belief(name="user_pref_length", mu=200.0))
    net.add_memory(Belief(name="project_deadline", mu=15.0))

    retriever = BeliefRetriever(net, descriptions={
        "user_pref_length": "user's preferred response length",
        "project_deadline": "project deadline date",
    })
    matches = retriever.find(question="when is the project due?", top_k=3)
    # matches[0] = BeliefMatch(name='project_deadline', score=0.78, ...)

Notes:
  - Uses sentence-transformers/all-MiniLM-L6-v2 (22M params, cached
    locally already). 384-dim embeddings, ~10ms per query on CPU.
  - Index built lazily on first .find(). Call .refresh() if beliefs
    are added/removed from the network later.
  - Returns matches with cosine similarity scores; caller decides
    threshold (typically 0.4-0.5 for "this is about that belief",
    below 0.3 for "no clear match").
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import re


DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class BeliefMatch:
    """One result from BeliefRetriever.find()."""
    name: str            # belief name in the network
    score: float         # cosine similarity, [-1, 1] but typically [0, 1]
    description: str     # human-readable description used for matching
    layer: Optional[str] # 'memory' or 'concept' or None

    def __repr__(self) -> str:
        return f"BeliefMatch(name={self.name!r}, score={self.score:.3f})"


def humanize_belief_name(name: str) -> str:
    """
    Convert a belief name like 'user_pref_length' into a phrase like
    'user pref length' so the encoder has natural-language input even
    when no description is provided.
    """
    spaced = name.replace("_", " ").replace("-", " ")
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", spaced)
    return spaced.lower().strip()


class BeliefRetriever:
    """
    Semantic-search index over the beliefs in a HierarchicalNetwork.

    Args:
        network: a populated HierarchicalNetwork (from brain.core.hierarchy).
        descriptions: optional mapping of belief_name -> human description.
                      Beliefs without descriptions fall back to a humanized
                      version of their name.
        encoder_name: HuggingFace sentence-transformer model ID.

    The index is built lazily on first .find() call.
    """

    def __init__(
        self,
        network,
        descriptions: Optional[dict[str, str]] = None,
        encoder_name: str = DEFAULT_ENCODER,
    ):
        self.network = network
        self.descriptions = descriptions or {}
        self.encoder_name = encoder_name
        self._encoder = None
        self._belief_names: list[str] = []
        self._belief_descriptions: list[str] = []
        self._belief_layers: list[Optional[str]] = []
        self._embeddings = None  # numpy array, shape (n_beliefs, 384)

    def _load_encoder(self) -> None:
        """Lazy-load the sentence-transformer model on first use."""
        if self._encoder is not None:
            return
        from brain.llm.local_embeddings import build_sentence_or_hashing_encoder

        self._encoder = build_sentence_or_hashing_encoder(self.encoder_name)

    def _collect_beliefs(self) -> None:
        """
        Walk the HierarchicalNetwork and collect every belief's name,
        description, and level. Builds the parallel lists we'll embed.

        HierarchicalNetwork stores beliefs in a single flat BeliefNetwork
        (network.network.beliefs) and tags each belief's level via
        network.levels[name] -> 'memory' | 'concept'.
        """
        self._belief_names = []
        self._belief_descriptions = []
        self._belief_layers = []

        # Iterate the inner BeliefNetwork's flat belief dict
        for belief_name in self.network.network.beliefs.keys():
            desc = self.descriptions.get(
                belief_name,
                humanize_belief_name(belief_name),
            )
            level = self.network.levels.get(belief_name)
            self._belief_names.append(belief_name)
            self._belief_descriptions.append(desc)
            self._belief_layers.append(level)

    def _build_index(self) -> None:
        """Encode all belief descriptions into the embedding matrix."""
        self._load_encoder()
        self._collect_beliefs()
        if not self._belief_descriptions:
            self._embeddings = None
            return
        raw = self._encoder.encode(
            self._belief_descriptions,
            convert_to_numpy=True,
            normalize_embeddings=True,  # so dot product == cosine sim
        )
        import numpy as np

        # Phase 5.9: halve RAM for the belief matrix at rest (float32 → float16)
        self._embeddings = raw.astype(np.float16)

    def refresh(self) -> None:
        """Rebuild the index. Call when beliefs are added/removed."""
        self._embeddings = None
        self._build_index()

    def find(self, question: str, top_k: int = 3) -> list[BeliefMatch]:
        """
        Return the top-k most semantically similar beliefs to `question`.

        Sorted by descending similarity score. Returns fewer than top_k
        if the network has fewer beliefs.
        """
        if self._embeddings is None:
            self._build_index()
        if self._embeddings is None or len(self._belief_names) == 0:
            return []

        import numpy as np

        q_emb = self._encoder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        mat = self._embeddings.astype(np.float32)
        scores = (mat @ q_emb.T).flatten()

        k = min(top_k, len(scores))
        top_indices = np.argsort(-scores)[:k]

        return [
            BeliefMatch(
                name=self._belief_names[i],
                score=max(-1.0, min(1.0, float(scores[i]))),
                description=self._belief_descriptions[i],
                layer=self._belief_layers[i],
            )
            for i in top_indices
        ]

    def is_loaded(self) -> bool:
        """True if the encoder and index have been built."""
        return self._embeddings is not None or (
            self._encoder is not None and len(self._belief_names) == 0
        )
