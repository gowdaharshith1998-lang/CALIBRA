"""
open_categorical.py — Phase 4a.2 (Z).

OpenCategoricalBelief: categorical belief over an open vocabulary, where
new observations get clustered with semantically-similar existing values
via sentence-transformer embeddings.

The difference from CategoricalBelief:
  - CategoricalBelief: you provide categories at construction; new categories
    can be added at update() time but each new STRING is its own category.
    "software engineer" and "developer" become two separate alphas.
  - OpenCategoricalBelief: new observations are embedded and compared to
    existing canonical values. If similarity to an existing value >= match
    threshold, the existing canonical's count increments (a vote, not a
    new category). Otherwise the value becomes a new canonical with count 1.

Use case: open-vocabulary fields like "user's job", "favorite restaurant",
"city of residence" — where the answer space isn't enumerable up-front.

Constraint: this module uses sentence-transformers for embeddings, the same
encoder used by BeliefRetriever. No LLM calls. ~10ms per update (encoding).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import math
import time

from brain.core.belief import MatchOutcome, DECAY_MIN, DECAY_MAX

# Numerical floor — never let alpha/count fall to zero
COUNT_FLOOR = 1e-6

# Default similarity above which a new observation is treated as a vote
# for an existing canonical value rather than spawning a new category.
DEFAULT_VALUE_MATCH_THRESHOLD = 0.80

# Phase 4c.2 — auto-detect threshold: similarity at or above this to an
# existing canonical counts as CONFIRMING (independent of value_match_threshold,
# which governs spawn-vs-vote routing).
AUTO_DETECT_CONFIRM_SIMILARITY = 0.85

# Encoder model — same as BeliefRetriever uses, so the singleton is shared
DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# Module-level encoder singleton (lazy-loaded, shared across instances)
# ============================================================

_encoder_cache = None


def _get_encoder():
    """Return the shared sentence-transformer encoder. Lazy-loaded.

    Same pattern as BeliefRetriever — multiple OpenCategoricalBelief
    instances share one encoder rather than each loading their own
    (which would waste ~90MB per belief).
    """
    global _encoder_cache
    if _encoder_cache is None:
        from brain.llm.local_embeddings import build_sentence_or_hashing_encoder

        _encoder_cache = build_sentence_or_hashing_encoder(DEFAULT_ENCODER)
    return _encoder_cache


def _encode_one(text: str):
    """Encode a single string to a normalized embedding (numpy array)."""
    encoder = _get_encoder()
    emb = encoder.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return emb[0]


def _cosine(a, b) -> float:
    """Cosine similarity between two already-normalized vectors."""
    import numpy as np
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    return float(np.dot(a32, b32))


# ============================================================
# OpenCategoricalBelief
# ============================================================

@dataclass(slots=True)
class OpenCategoricalBelief:
    """A categorical belief over an open vocabulary.

    Internally stores each *canonical* observed value with:
      - canonical_text: the first wording we saw of this category
      - count: pseudo-count (alpha) for Dirichlet-style probability
      - embedding: cached embedding of canonical_text (numpy array)
      - aliases: list of other wordings that clustered to this canonical

    Operations match CategoricalBelief's interface where possible so
    callers can treat it polymorphically:
      - update(category, evidence_weight): cluster-aware update
      - surprise(observation): -log P(observation) with embedding lookup
      - predict(): (most_likely_canonical, probability)
      - confidence(): 0-1 score
      - is_uncertain(threshold): True if confidence < threshold
      - decay(rate): shrink all counts (forgetting)
    """

    name: str
    # Each canonical is stored as a dict with keys: canonical_text, count,
    # embedding (np.ndarray), aliases (list of str). Stored as list for
    # ordered access; dict keyed by canonical_text would also work.
    canonicals: list = field(default_factory=list)
    last_update: float = field(default_factory=time.time)
    n_updates: int = 0
    log_likelihood_sum: float = 0.0
    # Phase 4b.0: per-belief evidence log for joint_log_likelihood().
    # Each entry is the raw observed string passed to update() —
    # NOT the canonical it clustered into. We need raw strings
    # because joint-F may be computed under a different post-merge
    # canonical structure.
    evidence_log: list = field(default_factory=list)
    # Phase 4c.1: reliability tracking
    n_confirmed: int = 0
    n_contradicted: int = 0
    # Per-instance threshold override (defaults to module constant).
    # Lower threshold = looser clustering (more votes consolidated together).
    # Higher threshold = stricter clustering (more separate categories).
    value_match_threshold: float = DEFAULT_VALUE_MATCH_THRESHOLD
    merged_from: Optional[list[str]] = field(default=None, repr=False)

    def total_count(self) -> float:
        """Sum of all canonical counts."""
        if not self.canonicals:
            return 0.0
        return sum(c["count"] for c in self.canonicals)

    def probabilities(self) -> dict:
        """Return {canonical_text: probability} over current canonicals."""
        total = self.total_count()
        if total <= 0:
            return {c["canonical_text"]: 0.0 for c in self.canonicals}
        return {
            c["canonical_text"]: c["count"] / total
            for c in self.canonicals
        }

    def _find_matching_canonical(self, observation: str):
        """Return (index, similarity) of the closest canonical, or (None, 0.0)
        if no canonicals exist yet.

        Does NOT apply the threshold — caller decides whether the match
        is good enough to count as a vote.
        """
        if not self.canonicals:
            return (None, 0.0)
        obs_emb = _encode_one(observation)
        best_idx = 0
        best_sim = _cosine(obs_emb, self.canonicals[0]["embedding"])
        for i in range(1, len(self.canonicals)):
            sim = _cosine(obs_emb, self.canonicals[i]["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        return (best_idx, best_sim)

    def update(self, category: str, evidence_weight: float = 1.0) -> float:
        """Cluster-aware update.

        Algorithm:
          1. If no canonicals yet: spawn new canonical with this value
          2. Else: find nearest canonical by embedding similarity
          3. If similarity >= value_match_threshold:
               - Add evidence_weight to that canonical's count
               - Append observation to its aliases (if novel wording)
             Else:
               - Spawn new canonical with this value

        Returns surprise of the observation under the *current* (pre-update)
        distribution.
        """
        if evidence_weight < 0:
            raise ValueError(
                f"evidence_weight must be >= 0, got {evidence_weight}"
            )

        # Compute surprise BEFORE update (under pre-update distribution)
        surprise_value = self.surprise(category)

        # Track log-likelihood for the accuracy term, skipping infinities
        # (unknown observations) which would corrupt the rolling stat.
        if math.isfinite(surprise_value):
            self.log_likelihood_sum += -surprise_value

        idx, similarity = self._find_matching_canonical(category)

        # Phase 4c.2: classify outcome BEFORE state mutation. Reuses the
        # idx/similarity already computed above — no extra encode.
        outcome = self._pre_update_evaluate(idx, similarity)
        if outcome == MatchOutcome.CONFIRMING:
            self.confirm()
        elif outcome == MatchOutcome.CONTRADICTING:
            self.contradict()

        if idx is None:
            # First observation ever — spawn the first canonical
            self._spawn_canonical(category, evidence_weight)
        elif similarity >= self.value_match_threshold:
            # Vote for the matched canonical
            self.canonicals[idx]["count"] += evidence_weight
            # Track the wording if we haven't seen this exact string before
            if category != self.canonicals[idx]["canonical_text"]:
                if category not in self.canonicals[idx]["aliases"]:
                    self.canonicals[idx]["aliases"].append(category)
        else:
            # Below threshold — distinct enough to be its own canonical
            self._spawn_canonical(category, evidence_weight)

        self.last_update = time.time()
        # Phase 4b.0: log raw evidence for joint_log_likelihood().
        self.evidence_log.append(category)
        self.n_updates += 1
        return surprise_value

    def _spawn_canonical(self, text: str, count: float) -> None:
        """Add a new canonical with the given text and starting count."""
        import numpy as np

        emb = np.asarray(_encode_one(text), dtype=np.float16)
        self.canonicals.append({
            "canonical_text": text,
            "count": float(count),
            "embedding": emb,
            "aliases": [],
        })

    def surprise(self, observation: str) -> float:
        """-log P(observation) under the current distribution.

        For an open-categorical, P(observation) is computed by:
          1. Find nearest canonical by embedding similarity
          2. If similarity >= match threshold: P = count[match] / total
          3. Else: observation is "unknown" → return inf (max surprise)
        """
        total = self.total_count()
        if total <= 0:
            # Empty belief — unknown observation under no information
            return 0.0

        idx, similarity = self._find_matching_canonical(observation)
        if idx is None:
            return float("inf")

        if similarity < self.value_match_threshold:
            # Doesn't match any canonical → maximally surprising
            return float("inf")

        prob = self.canonicals[idx]["count"] / total
        if prob <= 0:
            return float("inf")
        return -math.log(prob)

    def decay(self, rate: float = 0.99) -> None:
        """Shrink all canonical counts. Forgetting over time."""
        if not 0 < rate <= 1:
            raise ValueError(f"decay rate must be in (0, 1], got {rate}")
        for c in self.canonicals:
            c["count"] = max(COUNT_FLOOR, c["count"] * rate)

    def predict(self):
        """Return (most_likely_canonical_text, its_probability)."""
        if not self.canonicals:
            return (None, 0.0)
        probs = self.probabilities()
        best = max(probs, key=probs.get)
        return (best, probs[best])

    def entropy(self) -> float:
        """Shannon entropy of the current distribution. Higher = more uncertain."""
        probs = self.probabilities()
        if not probs:
            return 0.0
        h = 0.0
        for p in probs.values():
            if p > 0:
                h -= p * math.log(p)
        return h

    def confidence(self) -> float:
        """0-1 confidence score, blending sample size with concentration.

        Same formula as CategoricalBelief.confidence():
          sample_factor = n_updates / (n_updates + 2)
          concentration = 1 - entropy / max_entropy
          confidence = sample_factor + 0.2 * concentration  (clipped to [0,1])
        """
        if self.n_updates == 0:
            return 0.0
        sample_factor = self.n_updates / (self.n_updates + 2)
        if not self.canonicals or len(self.canonicals) <= 1:
            return min(1.0, sample_factor)
        max_entropy = math.log(len(self.canonicals))
        if max_entropy <= 0:
            concentration = 1.0
        else:
            concentration = max(0.0, 1.0 - self.entropy() / max_entropy)
        return max(0.0, min(1.0, sample_factor + 0.2 * concentration))

    def is_uncertain(self, threshold: float = 0.5) -> bool:
        """True if confidence is below threshold."""
        return self.confidence() < threshold

    def top_k(self, k: int = 3):
        """Return top-k canonicals by probability, descending."""
        probs = self.probabilities()
        sorted_canonicals = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        return sorted_canonicals[:k]

    def aliases_for(self, canonical_text: str) -> list:
        """Return the list of alias wordings that clustered to a canonical."""
        for c in self.canonicals:
            if c["canonical_text"] == canonical_text:
                return list(c["aliases"])
        return []

    def __repr__(self) -> str:
        if not self.canonicals:
            return f"OpenCategoricalBelief({self.name!r}: empty, n={self.n_updates})"
        top = self.top_k(3)
        top_str = ", ".join(f"{t}={p:.2f}" for t, p in top)
        conf = self.confidence()
        n_canonicals = len(self.canonicals)
        return (
            f"OpenCategoricalBelief({self.name!r}: "
            f"[{top_str}] ({n_canonicals} canonicals), "
            f"confidence={conf:.2f}, n={self.n_updates})"
        )

    # Phase 4c.1 — reliability tracking methods
    def reliability(self) -> float:
        """Laplace-smoothed Bernoulli rate of historical correctness."""
        return (self.n_confirmed + 1) / (self.n_confirmed + self.n_contradicted + 2)

    def confirm(self) -> None:
        """Record a confirmation. Increments n_confirmed."""
        self.n_confirmed += 1

    def contradict(self) -> None:
        """Record a contradiction. Increments n_contradicted."""
        self.n_contradicted += 1

    # Phase 4f — per-belief volatility-driven decay rate
    @property
    def volatility(self) -> float:
        """Volatility in [0, 1] derived from confirm/contradict track record.
        Default 0.5 if no track record yet."""
        total = self.n_confirmed + self.n_contradicted
        if total == 0:
            return 0.5
        return self.n_contradicted / total

    @property
    def decay_rate(self) -> float:
        """Per-unit-time effective decay rate in [DECAY_MIN, DECAY_MAX]."""
        return DECAY_MIN + (DECAY_MAX - DECAY_MIN) * self.volatility

    # Phase 4c.2 — auto-detect outcome classification
    def _pre_update_evaluate(self, idx, similarity: float) -> MatchOutcome:
        """Classify how the incoming observation lines up with existing
        canonicals BEFORE state mutation.

        Fresh belief (n_updates == 0 or no canonicals yet): NEUTRAL — first
        observation always spawns; not a contradiction.
        High similarity (>= AUTO_DETECT_CONFIRM_SIMILARITY): CONFIRMING.
        Below value_match_threshold (would spawn a new canonical):
        CONTRADICTING.
        Borderline band (value_match_threshold <= sim <
        AUTO_DETECT_CONFIRM_SIMILARITY): NEUTRAL.
        """
        if self.n_updates == 0 or idx is None:
            return MatchOutcome.NEUTRAL
        if similarity >= AUTO_DETECT_CONFIRM_SIMILARITY:
            return MatchOutcome.CONFIRMING
        if similarity < self.value_match_threshold:
            return MatchOutcome.CONTRADICTING
        return MatchOutcome.NEUTRAL
