"""
Persistence — save and load BeliefNetworks to/from JSON files.

Design choices:
- JSON over pickle (safe, human-readable, version-portable)
- Explicit type tags for polymorphic loading
- Versioned format (so future format changes are detectable)
- Atomic writes (write to .tmp, then rename — never corrupts on crash)

File format (version 1):
{
  "version": 1,
  "saved_at": <unix_timestamp>,
  "n_propagations": <int>,
  "beliefs": [
    {"type": "Belief", "name": str, "mu": float, "tau": float,
     "last_update": float, "n_updates": int},
    {"type": "CategoricalBelief", "name": str, "alphas": dict,
     "last_update": float, "n_updates": int}
  ],
  "edges": [
    [name_a, name_b, weight],
    ...
  ]
}
"""

from __future__ import annotations
import json
import os
import time
from pathlib import Path

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
from brain.core.network import BeliefNetwork


# Bump this if the file format changes in a backward-incompatible way
# Format version. v2 added prior_mu/prior_tau/log_likelihood_sum to Belief
# and prior_alphas/log_likelihood_sum to CategoricalBelief, for textbook
# variational free energy. v1 files load with priors snapshotted from
# their loaded state (original prior is unrecoverable from v1 data).
# v3 added evidence_log to all belief types (Phase 4b.0). The constant
# was not bumped at the time; backward compat worked anyway via .get(default).
# v4 adds n_confirmed / n_contradicted reliability counters (Phase 4c.1).
FORMAT_VERSION = 4


def _belief_to_dict(belief) -> dict:
    """Serialize a single belief to a JSON-safe dict."""
    # NOTE: isinstance() ordering matters — OpenCategoricalBelief must be
    # checked before CategoricalBelief if it ever subclasses it. Currently
    # they're independent dataclasses, but defensive ordering is cheap.
    if isinstance(belief, Belief):
        return {
            "type": "Belief",
            "name": belief.name,
            "mu": belief.mu,
            "tau": belief.tau,
            "last_update": belief.last_update,
            "n_updates": belief.n_updates,
            # v2 fields — prior snapshot + accuracy stat for free energy
            "prior_mu": belief.prior_mu,
            "prior_tau": belief.prior_tau,
            "log_likelihood_sum": belief.log_likelihood_sum,
            # v2 NIG fields (added Phase 4a.2 Y); default 0 for non-NIG
            "kappa": getattr(belief, "kappa", 0.0),
            "nu": getattr(belief, "nu", 0.0),
            "sigma_sq": getattr(belief, "sigma_sq", 0.0),
            # v3 evidence log (Phase 4b.0)
            "evidence_log": list(belief.evidence_log),
            # v4 reliability counters (Phase 4c.1)
            "n_confirmed": belief.n_confirmed,
            "n_contradicted": belief.n_contradicted,
        }
    elif isinstance(belief, OpenCategoricalBelief):
        # Embeddings serialize as plain float lists; numpy arrays
        # restored by _dict_to_belief.
        canonicals_serialized = []
        for c in belief.canonicals:
            emb = c["embedding"]
            # Handle numpy arrays and plain lists
            emb_list = emb.tolist() if hasattr(emb, "tolist") else list(emb)
            canonicals_serialized.append({
                "canonical_text": c["canonical_text"],
                "count": float(c["count"]),
                "embedding": emb_list,
                "aliases": list(c["aliases"]),
            })
        return {
            "type": "OpenCategoricalBelief",
            "name": belief.name,
            "canonicals": canonicals_serialized,
            "last_update": belief.last_update,
            "n_updates": belief.n_updates,
            "log_likelihood_sum": belief.log_likelihood_sum,
            "value_match_threshold": belief.value_match_threshold,
            # v3 evidence log (Phase 4b.0)
            "evidence_log": list(belief.evidence_log),
            # v4 reliability counters (Phase 4c.1)
            "n_confirmed": belief.n_confirmed,
            "n_contradicted": belief.n_contradicted,
        }
    elif isinstance(belief, CategoricalBelief):
        return {
            "type": "CategoricalBelief",
            "name": belief.name,
            "alphas": dict(belief.alphas),  # defensive copy
            "last_update": belief.last_update,
            "n_updates": belief.n_updates,
            # v2 fields — prior snapshot + accuracy stat for free energy
            "prior_alphas": dict(belief.prior_alphas),
            "log_likelihood_sum": belief.log_likelihood_sum,
            # v3 evidence log (Phase 4b.0)
            "evidence_log": list(belief.evidence_log),
            # v4 reliability counters (Phase 4c.1)
            "n_confirmed": belief.n_confirmed,
            "n_contradicted": belief.n_contradicted,
        }
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def _dict_to_belief(d: dict):
    """Deserialize a single belief dict back into the right class."""
    btype = d.get("type")
    # Phase 4b.0: evidence_log defaults to [] for v1/v2 files
    evidence_log = list(d.get("evidence_log", []))
    # Phase 4c.1: reliability counters default to 0 for pre-v4 files
    n_confirmed = int(d.get("n_confirmed", 0))
    n_contradicted = int(d.get("n_contradicted", 0))

    if btype == "Belief":
        # v2 fields default to current state if absent (loading a v1 file).
        # Original prior is unrecoverable from v1 data — snapshotting current
        # state means free energy is computed from this load forward.
        prior_mu = d.get("prior_mu", d["mu"])
        prior_tau = d.get("prior_tau", d["tau"])
        log_likelihood_sum = d.get("log_likelihood_sum", 0.0)
        # NIG fields (Phase 4a.2 Y); default 0 means plain Gaussian
        kappa = d.get("kappa", 0.0)
        nu = d.get("nu", 0.0)
        sigma_sq = d.get("sigma_sq", 0.0)
        return Belief(
            name=d["name"],
            mu=d["mu"],
            tau=d["tau"],
            last_update=d["last_update"],
            n_updates=d["n_updates"],
            prior_mu=prior_mu,
            prior_tau=prior_tau,
            log_likelihood_sum=log_likelihood_sum,
            kappa=kappa,
            nu=nu,
            sigma_sq=sigma_sq,
            evidence_log=evidence_log,
            n_confirmed=n_confirmed,
            n_contradicted=n_contradicted,
        )
    elif btype == "OpenCategoricalBelief":
        import numpy as np
        canonicals = []
        for c in d.get("canonicals", []):
            emb = c.get("embedding", [])
            canonicals.append({
                "canonical_text": c["canonical_text"],
                "count": float(c["count"]),
                "embedding": np.array(emb, dtype=np.float32) if emb else None,
                "aliases": list(c.get("aliases", [])),
            })
        return OpenCategoricalBelief(
            name=d["name"],
            canonicals=canonicals,
            last_update=d["last_update"],
            n_updates=d["n_updates"],
            log_likelihood_sum=d.get("log_likelihood_sum", 0.0),
            value_match_threshold=d.get("value_match_threshold", 0.80),
            evidence_log=evidence_log,
            n_confirmed=n_confirmed,
            n_contradicted=n_contradicted,
        )
    elif btype == "CategoricalBelief":
        # v2 fields default to current state if absent (v1 file).
        # If prior_alphas is missing, __post_init__ will snapshot the
        # current alphas as the prior automatically (see CategoricalBelief).
        prior_alphas = dict(d.get("prior_alphas", d["alphas"]))
        log_likelihood_sum = d.get("log_likelihood_sum", 0.0)
        return CategoricalBelief(
            name=d["name"],
            alphas=dict(d["alphas"]),
            last_update=d["last_update"],
            n_updates=d["n_updates"],
            prior_alphas=prior_alphas,
            log_likelihood_sum=log_likelihood_sum,
            evidence_log=evidence_log,
            n_confirmed=n_confirmed,
            n_contradicted=n_contradicted,
        )
    else:
        raise ValueError(f"Unknown belief type in saved data: {btype!r}")


def _network_to_dict(net: BeliefNetwork) -> dict:
    """Serialize the entire network to a JSON-safe dict."""
    # Collect unique edges (each edge appears twice in the symmetric adjacency).
    seen_edges = set()
    edges_list = []
    for a, neighbors in net.edges.items():
        for b, weight in neighbors.items():
            edge_key = tuple(sorted([a, b]))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            edges_list.append([edge_key[0], edge_key[1], weight])
    
    return {
        "version": FORMAT_VERSION,
        "saved_at": time.time(),
        "n_propagations": net.n_propagations,
        "beliefs": [_belief_to_dict(b) for b in net.beliefs.values()],
        "edges": edges_list,
    }


def _dict_to_network(data: dict) -> BeliefNetwork:
    """Deserialize a dict back into a BeliefNetwork."""
    version = data.get("version")
    if version is None:
        raise ValueError("Saved data missing 'version' field")
    if version > FORMAT_VERSION:
        raise ValueError(
            f"Saved data is from a newer format (v{version}), "
            f"this code only understands up to v{FORMAT_VERSION}"
        )
    
    net = BeliefNetwork()
    net.n_propagations = data.get("n_propagations", 0)
    
    # Add beliefs first (edges reference them)
    for belief_dict in data.get("beliefs", []):
        net.add_belief(_dict_to_belief(belief_dict))
    
    # Then connect edges
    for edge in data.get("edges", []):
        if len(edge) != 3:
            raise ValueError(f"Malformed edge in saved data: {edge!r}")
        name_a, name_b, weight = edge
        net.connect(name_a, name_b, weight=weight)
    
    return net


def save(net: BeliefNetwork, path: str | Path) -> None:
    """
    Save a BeliefNetwork to a JSON file atomically.
    
    Atomic write: writes to a .tmp file first, then renames.
    If the process crashes mid-write, the original file is untouched.
    """
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    
    # Make sure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)
    
    data = _network_to_dict(net)
    
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())  # force write to disk before rename
    
    # Atomic rename — old file is replaced only after new one is fully written
    os.replace(tmp_path, path)


def load(path: str | Path) -> BeliefNetwork:
    """Load a BeliefNetwork from a JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No saved brain at {path}")
    
    with open(path) as f:
        data = json.load(f)
    
    return _dict_to_network(data)


def save_summary(net: BeliefNetwork) -> dict:
    """
    Return a small summary dict (for logging / debugging).
    Doesn't include actual belief contents — just shape.
    """
    n_nodes, n_edges = net.size()
    n_continuous = sum(1 for b in net.beliefs.values() if isinstance(b, Belief))
    n_categorical = sum(
        1 for b in net.beliefs.values() if isinstance(b, CategoricalBelief)
    )
    return {
        "beliefs": n_nodes,
        "continuous": n_continuous,
        "categorical": n_categorical,
        "edges": n_edges,
        "propagations": net.n_propagations,
    }


# ─────────────────────────────────────────────────────────────────
# Hierarchy persistence (added Day 6)
# ─────────────────────────────────────────────────────────────────

from brain.core.hierarchy import HierarchicalNetwork

# Bumped: format v2 adds levels + parents fields for HierarchicalNetwork.
# v1 files (flat BeliefNetwork) still load via load() — they just have no levels.
HIERARCHY_FORMAT_VERSION = 2


def _hierarchy_to_dict(h: HierarchicalNetwork) -> dict:
    """Serialize a HierarchicalNetwork to a JSON-safe dict."""
    base = _network_to_dict(h.network)
    base["version"] = HIERARCHY_FORMAT_VERSION
    base["levels"] = dict(h.levels)
    # parents is dict[str, tuple[str, float]] — JSON needs lists, not tuples
    base["parents"] = {m: [c, w] for m, (c, w) in h.parents.items()}
    return base


def _dict_to_hierarchy(data: dict) -> HierarchicalNetwork:
    """Deserialize a dict back into a HierarchicalNetwork."""
    version = data.get("version")
    if version is None:
        raise ValueError("Saved data missing 'version' field")
    # Phase 4c.1: FORMAT_VERSION (flat-network beliefs) and
    # HIERARCHY_FORMAT_VERSION (hierarchy structure: levels + parents) evolve
    # independently. A v4 flat-network file (with reliability counters) being
    # loaded as a hierarchy is fine — the structure layer hasn't changed,
    # we just have richer beliefs inside. Accept up to the max of the two.
    _max_known_version = max(FORMAT_VERSION, HIERARCHY_FORMAT_VERSION)
    if version > _max_known_version:
        raise ValueError(
            f"Saved data is from a newer format (v{version}), "
            f"this code only understands up to v{_max_known_version}"
        )
    
    # Build the base network the same way load() does
    base_net = _dict_to_network(
        # Force v1-compatible read of the base network portion
        {**data, "version": min(version, FORMAT_VERSION)}
    )
    
    h = HierarchicalNetwork(network=base_net)
    
    # If file is v1 (no hierarchy fields), levels and parents are empty.
    # The HierarchicalNetwork still works — every node is just unleveled.
    levels = data.get("levels", {})
    parents_raw = data.get("parents", {})
    
    # Validate and assign levels
    for name, level in levels.items():
        if name not in base_net.beliefs:
            raise ValueError(
                f"Level references unknown belief: {name!r}"
            )
        if level not in ("memory", "concept"):
            raise ValueError(
                f"Invalid level for {name!r}: {level!r} "
                f"(must be 'memory' or 'concept')"
            )
        h.levels[name] = level
    
    # Validate and assign parent edges
    for memory_name, parent_data in parents_raw.items():
        if not isinstance(parent_data, (list, tuple)) or len(parent_data) != 2:
            raise ValueError(
                f"Malformed parent entry for {memory_name!r}: {parent_data!r}"
            )
        concept_name, weight = parent_data
        if memory_name not in base_net.beliefs:
            raise ValueError(f"Parent edge from unknown memory: {memory_name!r}")
        if concept_name not in base_net.beliefs:
            raise ValueError(f"Parent edge to unknown concept: {concept_name!r}")
        h.parents[memory_name] = (concept_name, float(weight))
    
    return h


def save_hierarchy(h: HierarchicalNetwork, path) -> None:
    """
    Save a HierarchicalNetwork to a JSON file atomically.
    Same atomic-write semantics as save() — crash-safe.
    """
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    
    data = _hierarchy_to_dict(h)
    
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    
    os.replace(tmp_path, path)


def load_hierarchy(path) -> HierarchicalNetwork:
    """
    Load a HierarchicalNetwork from a JSON file.
    Accepts both v1 (flat network) and v2 (hierarchical) formats.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No saved brain at {path}")
    
    with open(path) as f:
        data = json.load(f)
    
    return _dict_to_hierarchy(data)


def hierarchy_summary(h: HierarchicalNetwork) -> dict:
    """Return a small shape summary for the hierarchy."""
    return h.size()
