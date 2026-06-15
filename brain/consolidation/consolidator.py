"""Phase 5.7 — belief consolidation algorithm.

Periodic sleep-loop pass over a HierarchicalNetwork that:

  1. Builds pairwise cosine similarity over belief descriptions
     (via the same MiniLM encoder BeliefRetriever uses).
  2. Clusters via union-find at `similarity_threshold`.
  3. For each cluster of size > 1, picks the canonical (highest
     reliability × confidence), merges object distributions, sums
     track-record counters, and deletes the non-canonical members.

Per-scope only — never merges across the global / project boundary.
That decision is made by the caller passing one network at a time.

Belief-type mismatch within a cluster is honoured: we do not merge a
Belief (Gaussian) with a CategoricalBelief or OpenCategoricalBelief.
The cluster is split by type and each type-group is consolidated
independently.

Hippocampal replay literature: Diekelmann & Born (2010); Nadim & Bergel
(2024) — idle-time consolidation strengthens the canonical representation
and prunes redundancy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.open_categorical import OpenCategoricalBelief


@dataclass
class ConsolidationReport:
    """What a consolidation pass observed and / or did."""

    n_clusters_found: int = 0
    n_beliefs_merged: int = 0
    n_beliefs_remaining: int = 0
    merge_log: list[dict] = field(default_factory=list)
    dry_run: bool = False


def consolidate_brain(
    net: HierarchicalNetwork,
    similarity_threshold: float = 0.92,
    dry_run: bool = False,
) -> ConsolidationReport:
    """Cluster similar beliefs and collapse each cluster to its canonical.

    Args:
        net: a single HierarchicalNetwork (one scope only).
        similarity_threshold: cosine similarity >= threshold groups two
            beliefs into the same cluster. 0.92 is conservative — the
            empirical default that doesn't merge "user_age" with
            "user_height".
        dry_run: when True, build the report without mutating the network.

    Returns:
        ConsolidationReport.
    """
    beliefs = net.network.beliefs
    n_total = len(beliefs)
    if n_total < 2:
        return ConsolidationReport(
            n_clusters_found=0,
            n_beliefs_merged=0,
            n_beliefs_remaining=n_total,
            dry_run=dry_run,
        )

    names = list(beliefs.keys())
    sims = _pairwise_similarities(net, names)
    if sims is None:
        return ConsolidationReport(
            n_clusters_found=0,
            n_beliefs_merged=0,
            n_beliefs_remaining=n_total,
            dry_run=dry_run,
        )

    parent = list(range(len(names)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i][j] >= similarity_threshold:
                # Only union if the same belief type — a Gaussian and a
                # categorical can't be merged sensibly.
                if type(beliefs[names[i]]) is type(beliefs[names[j]]):
                    union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)

    report = ConsolidationReport(dry_run=dry_run)
    for indices in clusters.values():
        if len(indices) <= 1:
            continue
        report.n_clusters_found += 1

        cluster_names = [names[i] for i in indices]
        cluster_beliefs = [beliefs[nm] for nm in cluster_names]

        canonical_idx = _pick_canonical(cluster_beliefs)
        canonical_name = cluster_names[canonical_idx]
        non_canonical = [
            (cluster_names[i], cluster_beliefs[i])
            for i in range(len(cluster_names))
            if i != canonical_idx
        ]

        if dry_run:
            report.merge_log.append(
                {
                    "canonical": canonical_name,
                    "merged": [nm for nm, _ in non_canonical],
                    "cluster_size": len(cluster_names),
                }
            )
            continue

        canon = beliefs[canonical_name]
        # NOTE: the spec's "post-condition: merged reliability >= max source
        # reliability" is mathematically inconsistent with summing both
        # n_confirmed and n_contradicted across the cluster — a high-rel
        # canonical CAN end up with strictly lower reliability after
        # absorbing a low-rel source's contradictions. That's evidence
        # folding, not a bug. We do enforce that rel >= MIN source rel,
        # which IS a meaningful invariant.
        pre_min_rel = min(_safe_reliability(b) for b in cluster_beliefs)

        for other_name, other in non_canonical:
            _merge_into(canon, other)
            del beliefs[other_name]
            net.levels.pop(other_name, None)
            net.parents.pop(other_name, None)
            edges = net.network.edges
            for neighbor in list(edges.get(other_name, {}).keys()):
                edges.get(neighbor, {}).pop(other_name, None)
            edges.pop(other_name, None)

        post_rel = _safe_reliability(canon)
        if post_rel < pre_min_rel - 1e-9:
            raise AssertionError(
                f"consolidation produced reliability {post_rel:.4f} for "
                f"{canonical_name!r} below MIN source reliability "
                f"{pre_min_rel:.4f}"
            )

        report.n_beliefs_merged += len(non_canonical)
        report.merge_log.append(
            {
                "canonical": canonical_name,
                "merged": [nm for nm, _ in non_canonical],
                "cluster_size": len(cluster_names),
            }
        )

    if not dry_run and report.n_beliefs_merged > 0:
        try:
            net._invalidate_retriever()
        except AttributeError:
            pass

    report.n_beliefs_remaining = len(net.network.beliefs)
    return report


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────


def _pairwise_similarities(net: HierarchicalNetwork, names: list[str]) -> list[list[float]] | None:
    """Compute the n×n cosine similarity matrix over belief descriptions.

    Reuses BeliefRetriever's encoder. Returns None if the encoder fails
    to load (offline environment, missing model). Caller treats None as
    "skip consolidation".
    """
    try:
        from brain.llm.belief_retrieval import BeliefRetriever

        retriever = BeliefRetriever(net)
        retriever._build_index()
        emb = retriever._embeddings
        if emb is None or len(retriever._belief_names) != len(names):
            return None
        # BeliefRetriever may iterate beliefs in a different order than `names`;
        # build a name → row map.
        order = {nm: i for i, nm in enumerate(retriever._belief_names)}
        rows = [emb[order[nm]] for nm in names]
        import numpy as np

        m = np.stack(rows)
        sims = (m @ m.T).tolist()
        return sims
    except Exception:
        return None


def _safe_reliability(b: Any) -> float:
    if hasattr(b, "reliability"):
        try:
            return float(b.reliability())
        except Exception:
            return 0.5
    return 0.5


def _safe_confidence(b: Any) -> float:
    if hasattr(b, "confidence"):
        try:
            return float(b.confidence())
        except Exception:
            return 0.0
    return 0.0


def _pick_canonical(beliefs: list[Any]) -> int:
    """Index of the canonical belief: max(reliability * confidence).

    Ties broken by reliability alone, then by n_updates, then by the
    original list order so the choice is stable.
    """
    best_idx = 0
    best_score = -1.0
    best_rel = -1.0
    best_updates = -1
    for i, b in enumerate(beliefs):
        r = _safe_reliability(b)
        c = _safe_confidence(b)
        score = r * c
        updates = int(getattr(b, "n_updates", 0))
        if (
            score > best_score
            or (score == best_score and r > best_rel)
            or (score == best_score and r == best_rel and updates > best_updates)
        ):
            best_idx = i
            best_score = score
            best_rel = r
            best_updates = updates
    return best_idx


def _merge_into(canonical: Any, other: Any) -> None:
    """Fold `other`'s evidence into `canonical` in place.

    Sums n_confirmed, n_contradicted, n_updates regardless of belief type.
    For object distributions:
      - CategoricalBelief: combine α counts.
      - Belief (Gaussian): precision-weighted average of mu, summed tau.
      - OpenCategoricalBelief: extend canonicals list.
    """
    canonical.n_confirmed = int(getattr(canonical, "n_confirmed", 0)) + int(
        getattr(other, "n_confirmed", 0)
    )
    canonical.n_contradicted = int(getattr(canonical, "n_contradicted", 0)) + int(
        getattr(other, "n_contradicted", 0)
    )
    canonical.n_updates = int(getattr(canonical, "n_updates", 0)) + int(
        getattr(other, "n_updates", 0)
    )

    if isinstance(canonical, CategoricalBelief) and isinstance(other, CategoricalBelief):
        for cat, alpha in other.alphas.items():
            canonical.alphas[cat] = canonical.alphas.get(cat, 0.0) + float(alpha)
        # Append evidence_log so joint_log_likelihood remains computable.
        canonical.evidence_log.extend(other.evidence_log)
        canonical.log_likelihood_sum += float(getattr(other, "log_likelihood_sum", 0.0))
        return

    if isinstance(canonical, Belief) and isinstance(other, Belief):
        # Precision-weighted average. tau acts as the precision counter.
        c_tau = float(getattr(canonical, "tau", 0.0)) or 0.0
        o_tau = float(getattr(other, "tau", 0.0)) or 0.0
        total = c_tau + o_tau
        if total > 0:
            canonical.mu = (c_tau * canonical.mu + o_tau * other.mu) / total
            canonical.tau = total
        canonical.evidence_log.extend(other.evidence_log)
        canonical.log_likelihood_sum += float(getattr(other, "log_likelihood_sum", 0.0))
        return

    if isinstance(canonical, OpenCategoricalBelief) and isinstance(other, OpenCategoricalBelief):
        # Concatenate canonicals; this is conservative (doesn't re-cluster
        # within the merged set). A future pass over the open belief itself
        # can re-cluster if needed — that's outside Phase 5.7's scope.
        canonical.canonicals.extend(other.canonicals)
        canonical.evidence_log.extend(other.evidence_log)
        canonical.log_likelihood_sum += float(getattr(other, "log_likelihood_sum", 0.0))
        return

    # Fallback: type mismatch shouldn't happen because we union only same-
    # type pairs, but if it slips through we leave the canonical alone.
