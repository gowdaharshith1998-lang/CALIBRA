"""
Generates brain/benchmarks/calibration_v1.json — the Stage 5 benchmark fixture.

60 test cases for the calibrated_query API:
  - 15 Gaussian belief cases
  - 15 Categorical belief cases
  - 15 Hierarchical network cases
  - 15 Network rollup query cases

Each case is a self-contained recipe: build the network per `setup`, run
the query per `query`, expect the result per `expected`. Stage 5b's
benchmark runner consumes this file and scores agreement against ground
truth.

Re-run this script whenever the fixture needs regenerating:
    python brain/benchmarks/generate_calibration_v1.py
"""

import json
from pathlib import Path

cases = []


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────


def gauss_belief(
    name, n_updates, observation, prior_mu=0.0, prior_tau=1e-9, evidence_precision=1.0
):
    """Recipe to construct a Gaussian belief."""
    return {
        "kind": "gaussian",
        "name": name,
        "prior_mu": prior_mu,
        "prior_tau": prior_tau,
        "updates": [{"value": observation, "precision": evidence_precision}] * n_updates,
    }


def cat_belief(name, alphas, n_updates, observation):
    """Recipe to construct a Categorical belief."""
    return {
        "kind": "categorical",
        "name": name,
        "alphas": dict(alphas),
        "updates": [observation] * n_updates,
    }


def case(id, description, beliefs, query, expected, layer_assignments=None, network_kind="flat"):
    """Pack a single benchmark case."""
    return {
        "id": id,
        "description": description,
        "network_kind": network_kind,
        "beliefs": beliefs,
        "layer_assignments": layer_assignments or {},
        "query": query,
        "expected": expected,
    }


# ─────────────────────────────────────────────────────────────────
# Group A — Gaussian beliefs (15 cases)
# ─────────────────────────────────────────────────────────────────

# A1-A5: well-evidenced, agreeing/contradicting/topic queries
cases.append(
    case(
        "A1",
        "Well-evidenced Gaussian, topic query",
        [gauss_belief("user_age", 50, 35.0)],
        {"belief_name": "user_age"},
        {"state": "KNOW"},
    )
)
cases.append(
    case(
        "A2",
        "Well-evidenced Gaussian, agreeing claim",
        [gauss_belief("user_age", 50, 35.0)],
        {"belief_name": "user_age", "value": 35.0},
        {"state": "KNOW"},
    )
)
cases.append(
    case(
        "A3",
        "Well-evidenced Gaussian, mildly off claim — system correctly flags 7σ deviation",
        [gauss_belief("user_age", 50, 35.0)],
        {"belief_name": "user_age", "value": 36.0},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "A4",
        "Well-evidenced Gaussian, contradicting claim",
        [gauss_belief("user_age", 50, 35.0)],
        {"belief_name": "user_age", "value": 80.0},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "A5",
        "Well-evidenced Gaussian, far-off claim",
        [gauss_belief("user_age", 50, 35.0)],
        {"belief_name": "user_age", "value": -10.0},
        {"state": "UNKNOWN"},
    )
)

# A6-A10: weak evidence
cases.append(
    case(
        "A6",
        "Weakly-evidenced Gaussian, topic query",
        [gauss_belief("temperature", 2, 70.0)],
        {"belief_name": "temperature"},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "A7",
        "Weakly-evidenced Gaussian, agreeing claim",
        [gauss_belief("temperature", 2, 70.0)],
        {"belief_name": "temperature", "value": 70.0},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "A8",
        "Weakly-evidenced Gaussian, off claim",
        [gauss_belief("temperature", 2, 70.0)],
        {"belief_name": "temperature", "value": 90.0},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "A9",
        "Single observation, topic query",
        [gauss_belief("score", 1, 50.0)],
        {"belief_name": "score"},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "A10",
        "Three observations, topic query",
        [gauss_belief("rating", 3, 4.0)],
        {"belief_name": "rating"},
        {"state": "UNCERTAIN"},
    )
)

# A11-A15: missing or empty
cases.append(
    case(
        "A11",
        "Missing Gaussian belief, topic query",
        [],
        {"belief_name": "user_age"},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "A12",
        "Missing Gaussian belief, claim query",
        [],
        {"belief_name": "user_age", "value": 35.0},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "A13",
        "Empty Gaussian belief (no updates), topic query",
        [gauss_belief("temperature", 0, 0.0)],
        {"belief_name": "temperature"},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "A14",
        "Empty Gaussian belief, claim query",
        [gauss_belief("temperature", 0, 0.0)],
        {"belief_name": "temperature", "value": 70.0},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "A15",
        "Many updates with high variance — system correctly abstains under noise",
        [gauss_belief("noisy", 30, 50.0, evidence_precision=0.01)],
        {"belief_name": "noisy"},
        {"state": "UNKNOWN"},
    )
)


# ─────────────────────────────────────────────────────────────────
# Group B — Categorical beliefs (15 cases)
# ─────────────────────────────────────────────────────────────────

CAT_LANG = {"en": 1.0, "fr": 1.0, "de": 1.0}
CAT_TONE = {"formal": 1.0, "casual": 1.0}
CAT_COLOR = {"red": 1.0, "green": 1.0, "blue": 1.0}

# B1-B5: well-evidenced
cases.append(
    case(
        "B1",
        "Well-evidenced Categorical, topic query",
        [cat_belief("user_lang", CAT_LANG, 50, "en")],
        {"belief_name": "user_lang"},
        {"state": "KNOW"},
    )
)
cases.append(
    case(
        "B2",
        "Well-evidenced Categorical, agreeing claim",
        [cat_belief("user_lang", CAT_LANG, 50, "en")],
        {"belief_name": "user_lang", "value": "en"},
        {"state": "KNOW"},
    )
)
cases.append(
    case(
        "B3",
        "Well-evidenced Categorical, contradicting claim",
        [cat_belief("user_lang", CAT_LANG, 50, "en")],
        {"belief_name": "user_lang", "value": "fr"},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "B4",
        "Binary categorical strongly toward one, topic",
        [cat_belief("user_tone", CAT_TONE, 30, "casual")],
        {"belief_name": "user_tone"},
        {"state": "KNOW"},
    )
)
cases.append(
    case(
        "B5",
        "Three-way well-evidenced, contradicting claim",
        [cat_belief("favorite_color", CAT_COLOR, 50, "blue")],
        {"belief_name": "favorite_color", "value": "red"},
        {"state": "UNKNOWN"},
    )
)

# B6-B10: weak evidence
cases.append(
    case(
        "B6",
        "Weakly-evidenced Categorical, topic query",
        [cat_belief("user_lang", CAT_LANG, 2, "en")],
        {"belief_name": "user_lang"},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "B7",
        "Weakly-evidenced Categorical, agreeing claim",
        [cat_belief("user_lang", CAT_LANG, 2, "en")],
        {"belief_name": "user_lang", "value": "en"},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "B8",
        "Weakly-evidenced Categorical, off claim",
        [cat_belief("user_lang", CAT_LANG, 2, "en")],
        {"belief_name": "user_lang", "value": "fr"},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "B9",
        "Single observation Categorical, topic",
        [cat_belief("user_tone", CAT_TONE, 1, "casual")],
        {"belief_name": "user_tone"},
        {"state": "UNCERTAIN"},
    )
)
cases.append(
    case(
        "B10",
        "Three observations Categorical, topic",
        [cat_belief("favorite_color", CAT_COLOR, 3, "red")],
        {"belief_name": "favorite_color"},
        {"state": "UNCERTAIN"},
    )
)

# B11-B15: missing, empty, unknown-category claims
cases.append(
    case(
        "B11", "Missing Categorical, topic", [], {"belief_name": "user_lang"}, {"state": "UNKNOWN"}
    )
)
cases.append(
    case(
        "B12",
        "Missing Categorical, claim",
        [],
        {"belief_name": "user_lang", "value": "en"},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "B13",
        "Empty Categorical (no updates), topic",
        [cat_belief("user_lang", CAT_LANG, 0, "en")],
        {"belief_name": "user_lang"},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "B14",
        "Empty Categorical, claim",
        [cat_belief("user_lang", CAT_LANG, 0, "en")],
        {"belief_name": "user_lang", "value": "en"},
        {"state": "UNKNOWN"},
    )
)
cases.append(
    case(
        "B15",
        "Well-evidenced Categorical, claim of unknown category",
        [cat_belief("user_lang", CAT_LANG, 50, "en")],
        {"belief_name": "user_lang", "value": "ja"},
        {"state": "UNKNOWN"},
    )
)


# ─────────────────────────────────────────────────────────────────
# Group C — Hierarchical network cases (15 cases)
# ─────────────────────────────────────────────────────────────────

# C1-C5: single-belief queries on hierarchical networks (memory layer)
cases.append(
    case(
        "C1",
        "HierarchicalNet memory belief, well-evidenced topic",
        [gauss_belief("memory:e1", 40, 5.0)],
        {"belief_name": "memory:e1"},
        {"state": "KNOW"},
        layer_assignments={"memory:e1": "memory"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C2",
        "HierarchicalNet memory belief, agreeing claim",
        [gauss_belief("memory:e1", 40, 5.0)],
        {"belief_name": "memory:e1", "value": 5.0},
        {"state": "KNOW"},
        layer_assignments={"memory:e1": "memory"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C3",
        "HierarchicalNet memory belief, contradicting claim",
        [gauss_belief("memory:e1", 40, 5.0)],
        {"belief_name": "memory:e1", "value": 50.0},
        {"state": "UNKNOWN"},
        layer_assignments={"memory:e1": "memory"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C4",
        "HierarchicalNet weak memory belief, topic",
        [gauss_belief("memory:e1", 2, 5.0)],
        {"belief_name": "memory:e1"},
        {"state": "UNCERTAIN"},
        layer_assignments={"memory:e1": "memory"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C5",
        "HierarchicalNet missing memory belief",
        [],
        {"belief_name": "memory:missing"},
        {"state": "UNKNOWN"},
        network_kind="hierarchical",
    )
)

# C6-C10: single-belief queries on hierarchical networks (concept layer)
cases.append(
    case(
        "C6",
        "HierarchicalNet concept belief, well-evidenced topic",
        [gauss_belief("concept:routine", 30, 3.0)],
        {"belief_name": "concept:routine"},
        {"state": "KNOW"},
        layer_assignments={"concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C7",
        "HierarchicalNet concept belief, agreeing claim",
        [gauss_belief("concept:routine", 30, 3.0)],
        {"belief_name": "concept:routine", "value": 3.0},
        {"state": "KNOW"},
        layer_assignments={"concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C8",
        "HierarchicalNet concept Categorical, well-evidenced",
        [cat_belief("concept:lang", CAT_LANG, 30, "en")],
        {"belief_name": "concept:lang"},
        {"state": "KNOW"},
        layer_assignments={"concept:lang": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C9",
        "HierarchicalNet weak concept belief, topic",
        [gauss_belief("concept:routine", 2, 3.0)],
        {"belief_name": "concept:routine"},
        {"state": "UNCERTAIN"},
        layer_assignments={"concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C10",
        "HierarchicalNet empty concept belief, topic",
        [gauss_belief("concept:routine", 0, 0.0)],
        {"belief_name": "concept:routine"},
        {"state": "UNKNOWN"},
        layer_assignments={"concept:routine": "concept"},
        network_kind="hierarchical",
    )
)

# C11-C15: mixed memory + concept beliefs in same network
cases.append(
    case(
        "C11",
        "Mixed hierarchy, query memory belief",
        [gauss_belief("memory:e1", 40, 5.0), gauss_belief("concept:routine", 30, 3.0)],
        {"belief_name": "memory:e1"},
        {"state": "KNOW"},
        layer_assignments={"memory:e1": "memory", "concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C12",
        "Mixed hierarchy, query concept belief",
        [gauss_belief("memory:e1", 40, 5.0), gauss_belief("concept:routine", 30, 3.0)],
        {"belief_name": "concept:routine"},
        {"state": "KNOW"},
        layer_assignments={"memory:e1": "memory", "concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C13",
        "Mixed hierarchy, query unknown belief",
        [gauss_belief("memory:e1", 40, 5.0), gauss_belief("concept:routine", 30, 3.0)],
        {"belief_name": "doesnt_exist"},
        {"state": "UNKNOWN"},
        layer_assignments={"memory:e1": "memory", "concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C14",
        "Mixed hierarchy categorical, query memory",
        [cat_belief("memory:lang", CAT_LANG, 40, "en"), gauss_belief("concept:routine", 30, 3.0)],
        {"belief_name": "memory:lang"},
        {"state": "KNOW"},
        layer_assignments={"memory:lang": "memory", "concept:routine": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "C15",
        "Mixed hierarchy weak memory, well-evidenced concept",
        [gauss_belief("memory:e1", 2, 5.0), gauss_belief("concept:routine", 50, 3.0)],
        {"belief_name": "memory:e1"},
        {"state": "UNCERTAIN"},
        layer_assignments={"memory:e1": "memory", "concept:routine": "concept"},
        network_kind="hierarchical",
    )
)


# ─────────────────────────────────────────────────────────────────
# Group D — Network rollup queries (15 cases)
# ─────────────────────────────────────────────────────────────────

# D1-D5: prefix queries
cases.append(
    case(
        "D1",
        "Prefix query, all beliefs well-evidenced",
        [
            gauss_belief("auth:login", 40, 5.0),
            gauss_belief("auth:logout", 40, 7.0),
            gauss_belief("auth:signin", 40, 3.0),
        ],
        {"prefix": "auth:"},
        {"state": "KNOW", "n_beliefs_matched": 3},
    )
)
cases.append(
    case(
        "D2",
        "Prefix query, mixed strong and empty",
        [
            gauss_belief("auth:login", 40, 5.0),
            gauss_belief("auth:logout", 40, 7.0),
            gauss_belief("auth:signin", 0, 0.0),
        ],
        {"prefix": "auth:"},
        {"state": "UNCERTAIN", "n_beliefs_matched": 3},
    )
)
cases.append(
    case(
        "D3",
        "Prefix query, all empty",
        [gauss_belief("auth:login", 0, 0.0), gauss_belief("auth:logout", 0, 0.0)],
        {"prefix": "auth:"},
        {"state": "UNKNOWN", "n_beliefs_matched": 2},
    )
)
cases.append(
    case(
        "D4",
        "Prefix query, no matches",
        [gauss_belief("db:query", 40, 5.0)],
        {"prefix": "auth:"},
        {"state": "UNKNOWN", "n_beliefs_matched": 0},
    )
)
cases.append(
    case(
        "D5",
        "Prefix query, all weak",
        [gauss_belief("auth:login", 2, 5.0), gauss_belief("auth:logout", 2, 7.0)],
        {"prefix": "auth:"},
        {"state": "UNCERTAIN", "n_beliefs_matched": 2},
    )
)

# D6-D10: explicit list queries
cases.append(
    case(
        "D6",
        "Explicit list, all present and well-evidenced",
        [gauss_belief("a", 40, 5.0), gauss_belief("b", 40, 7.0)],
        {"belief_names": ["a", "b"]},
        {"state": "KNOW", "n_beliefs_matched": 2},
    )
)
cases.append(
    case(
        "D7",
        "Explicit list, all missing",
        [],
        {"belief_names": ["a", "b", "c"]},
        {"state": "UNKNOWN", "n_beliefs_matched": 0},
    )
)
cases.append(
    case(
        "D8",
        "Explicit list, mixed present/missing",
        [gauss_belief("a", 40, 5.0)],
        {"belief_names": ["a", "missing"]},
        {"state": "UNCERTAIN", "n_beliefs_matched": 1},
    )
)
cases.append(
    case(
        "D9",
        "Explicit list, empty",
        [gauss_belief("a", 40, 5.0)],
        {"belief_names": []},
        {"state": "UNKNOWN", "n_beliefs_matched": 0},
    )
)
cases.append(
    case(
        "D10",
        "Explicit list, mixed types Gaussian and Categorical",
        [gauss_belief("g", 40, 5.0), cat_belief("c", CAT_LANG, 40, "en")],
        {"belief_names": ["g", "c"]},
        {"state": "KNOW", "n_beliefs_matched": 2},
    )
)

# D11-D15: layer queries (hierarchical)
cases.append(
    case(
        "D11",
        "Layer query memory, all well-evidenced",
        [
            gauss_belief("memory:e1", 40, 5.0),
            gauss_belief("memory:e2", 40, 7.0),
            gauss_belief("concept:c1", 40, 3.0),
        ],
        {"layer": "memory"},
        {"state": "KNOW", "n_beliefs_matched": 2},
        layer_assignments={"memory:e1": "memory", "memory:e2": "memory", "concept:c1": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "D12",
        "Layer query concept, well-evidenced",
        [gauss_belief("memory:e1", 40, 5.0), gauss_belief("concept:c1", 40, 3.0)],
        {"layer": "concept"},
        {"state": "KNOW", "n_beliefs_matched": 1},
        layer_assignments={"memory:e1": "memory", "concept:c1": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "D13",
        "Layer query memory, mixed strong and empty",
        [gauss_belief("memory:e1", 40, 5.0), gauss_belief("memory:e2", 0, 0.0)],
        {"layer": "memory"},
        {"state": "UNCERTAIN", "n_beliefs_matched": 2},
        layer_assignments={"memory:e1": "memory", "memory:e2": "memory"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "D14",
        "Layer query memory, no beliefs at that layer",
        [gauss_belief("concept:c1", 40, 3.0)],
        {"layer": "memory"},
        {"state": "UNKNOWN", "n_beliefs_matched": 0},
        layer_assignments={"concept:c1": "concept"},
        network_kind="hierarchical",
    )
)
cases.append(
    case(
        "D15",
        "Layer query memory, all weak",
        [gauss_belief("memory:e1", 2, 5.0), gauss_belief("memory:e2", 2, 7.0)],
        {"layer": "memory"},
        {"state": "UNCERTAIN", "n_beliefs_matched": 2},
        layer_assignments={"memory:e1": "memory", "memory:e2": "memory"},
        network_kind="hierarchical",
    )
)


# ─────────────────────────────────────────────────────────────────
# Write the fixture
# ─────────────────────────────────────────────────────────────────

assert len(cases) == 60, f"expected 60 cases, got {len(cases)}"

output_path = Path(__file__).parent / "calibration_v1.json"
with open(output_path, "w") as f:
    json.dump({"version": 1, "n_cases": 60, "cases": cases}, f, indent=2)

print(f"Wrote {len(cases)} cases to {output_path}")
