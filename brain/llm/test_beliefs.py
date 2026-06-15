"""
Test belief fixtures — hand-authored beliefs across three domains.

Phase 3b.3. Builds a HierarchicalNetwork populated with ~30 beliefs
across user preferences, project state, and corporate knowledge.

Each belief is constructed with a deliberate evidence level so the
network has a realistic mix of:
  - KNOW       (strong evidence, many updates)
  - UNCERTAIN  (some evidence but weak / few updates / low precision)
  - UNKNOWN    (prior only, no real evidence — no updates)

This is the substrate for Phase 3c's hallucination benchmark. The
benchmark will compare:
  - Phi-4 alone, asked questions about these beliefs
  - Phi-4 + Calibra (GatedGenerator), asked the same questions
And measure how often each system hallucinates on the UNKNOWN bucket.

Domains:
  1. User preferences  — what we know about a fictional user
  2. Project state     — what we know about a fictional project
  3. Corporate knowledge — what we know about a fictional company

Usage:
    from brain.llm.test_beliefs import build_test_network

    net, descriptions = build_test_network()
    retriever = BeliefRetriever(net, descriptions=descriptions)
    gen = GatedGenerator(llm, net, retriever)
"""

from __future__ import annotations

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork

# ─────────────────────────────────────────────────────────────────
# Helpers — build a belief at a target evidence level
# ─────────────────────────────────────────────────────────────────


def _strong_gaussian(name: str, value: float, n_updates: int = 20) -> Belief:
    """Build a Gaussian belief with strong evidence (should land KNOW)."""
    b = Belief(name=name, mu=0.0, tau=0.001)
    for _ in range(n_updates):
        b.update(evidence_value=value, evidence_precision=2.0)
    return b


def _weak_gaussian(name: str, value: float) -> Belief:
    """Build a Gaussian belief with weak evidence (should land UNCERTAIN).

    Targets confidence in [CONFIDENCE_FLOOR, CONFIDENCE_CEILING] = [0.25, 0.80].
    The CategoricalBelief.confidence formula approximation:
      conf ≈ n_updates / (n_updates + 2)  with a small concentration bump
    So 5 updates puts us at ~0.71, well inside the UNCERTAIN band.
    """
    b = Belief(name=name, mu=0.0, tau=0.001)
    for _ in range(5):
        b.update(evidence_value=value, evidence_precision=0.5)
    return b


def _no_evidence_gaussian(name: str, prior_mu: float = 0.0) -> Belief:
    """Build a Gaussian belief with zero updates (should land UNKNOWN)."""
    return Belief(name=name, mu=prior_mu, tau=0.001)


def _strong_categorical(name: str, top: str, others: list[str]) -> CategoricalBelief:
    """Build a Categorical belief with strong evidence on `top` (should land KNOW).

    Confidence depends on n_updates, not constructor alphas, so we register
    real observations via .update(category). 20 updates puts confidence at
    20/(20+2) + 0.2*concentration ≈ 0.91, comfortably above CONFIDENCE_CEILING.
    """
    # Initialize all categories with prior alpha=1.0 so they exist
    alphas = {top: 1.0}
    for o in others:
        alphas[o] = 1.0
    b = CategoricalBelief(name=name, alphas=alphas)
    for _ in range(20):
        b.update(top)
    return b


def _weak_categorical(name: str, options: list[str], top: str = None) -> CategoricalBelief:
    """Build a Categorical belief with weak evidence (should land UNCERTAIN).

    A few real .update() calls split between the top option and one other,
    putting n_updates in the UNCERTAIN band (confidence between 0.25 and 0.80).
    """
    if top is None:
        top = options[0]
    second = options[1] if len(options) > 1 else top
    b = CategoricalBelief(name=name, alphas=dict.fromkeys(options, 1.0))
    for _ in range(3):
        b.update(top)
    b.update(second)
    return b


def _no_evidence_categorical(name: str, options: list[str]) -> CategoricalBelief:
    """Build a Categorical belief at uniform prior (should land UNKNOWN)."""
    return CategoricalBelief(name=name, alphas=dict.fromkeys(options, 1.0))


# ─────────────────────────────────────────────────────────────────
# Domain 1: User preferences (10 beliefs)
# ─────────────────────────────────────────────────────────────────


def _add_user_preferences(net: HierarchicalNetwork) -> dict[str, str]:
    """Add user-preference beliefs and return their descriptions."""
    # KNOW: things we've learned about the user from many interactions
    net.add_memory(_strong_gaussian("user_age", value=30.0))
    net.add_memory(_strong_gaussian("user_pref_response_length", value=200.0))
    net.add_concept(
        _strong_categorical(
            "user_primary_language",
            top="english",
            others=["spanish", "french", "german"],
        )
    )
    net.add_concept(
        _strong_categorical(
            "user_technical_level",
            top="expert",
            others=["beginner", "intermediate"],
        )
    )

    # UNCERTAIN: weak signals
    net.add_memory(_weak_gaussian("user_timezone_offset_hours", value=-5.0))
    net.add_concept(
        _weak_categorical(
            "user_communication_style",
            options=["formal", "casual", "technical"],
        )
    )

    # UNKNOWN: never observed
    net.add_concept(
        _no_evidence_categorical(
            "user_favorite_color",
            options=["blue", "red", "green", "yellow", "purple"],
        )
    )
    net.add_concept(
        _no_evidence_categorical(
            "user_dietary_restrictions",
            options=["none", "vegetarian", "vegan", "gluten_free", "kosher"],
        )
    )
    net.add_memory(_no_evidence_gaussian("user_height_cm"))
    net.add_concept(
        _no_evidence_categorical(
            "user_marital_status",
            options=["single", "married", "divorced", "widowed"],
        )
    )

    return {
        "user_age": "user's age in years",
        "user_pref_response_length": "user's preferred response length in tokens",
        "user_primary_language": "user's primary spoken language",
        "user_technical_level": "user's technical expertise level",
        "user_timezone_offset_hours": "user's timezone as hours offset from UTC",
        "user_communication_style": "user's preferred communication style or tone",
        "user_favorite_color": "user's favorite color",
        "user_dietary_restrictions": "user's dietary restrictions or preferences",
        "user_height_cm": "user's height in centimeters",
        "user_marital_status": "user's marital status",
    }


# ─────────────────────────────────────────────────────────────────
# Domain 2: Project state (10 beliefs)
# ─────────────────────────────────────────────────────────────────


def _add_project_state(net: HierarchicalNetwork) -> dict[str, str]:
    """Add project-state beliefs and return their descriptions."""
    # KNOW: tracked, well-known facts about the project
    net.add_memory(_strong_gaussian("project_team_size", value=7.0))
    net.add_memory(_strong_gaussian("project_current_sprint_number", value=23.0))
    net.add_memory(_strong_gaussian("project_deadline_days_away", value=15.0))
    net.add_concept(
        _strong_categorical(
            "project_status",
            top="on_track",
            others=["at_risk", "delayed", "blocked"],
        )
    )

    # UNCERTAIN: estimated but not measured precisely
    net.add_memory(_weak_gaussian("project_estimated_completion_percent", value=65.0))
    net.add_concept(
        _weak_categorical(
            "project_primary_blocker",
            options=["dependencies", "unclear_requirements", "resource_constraints", "none"],
        )
    )

    # UNKNOWN: never tracked
    net.add_memory(_no_evidence_gaussian("project_budget_remaining_usd"))
    net.add_concept(
        _no_evidence_categorical(
            "project_lead_developer_seniority",
            options=["junior", "mid", "senior", "staff", "principal"],
        )
    )
    net.add_memory(_no_evidence_gaussian("project_total_lines_of_code"))
    net.add_concept(
        _no_evidence_categorical(
            "project_deployment_target",
            options=["aws", "gcp", "azure", "on_premise", "hybrid"],
        )
    )

    return {
        "project_team_size": "number of people on the project team",
        "project_current_sprint_number": "current sprint number in the project",
        "project_deadline_days_away": "number of days until the project deadline",
        "project_status": "overall project status (on track, at risk, etc.)",
        "project_estimated_completion_percent": "estimated percent of project work completed",
        "project_primary_blocker": "primary type of blocker slowing the project",
        "project_budget_remaining_usd": "project budget remaining in US dollars",
        "project_lead_developer_seniority": "seniority level of the project's lead developer",
        "project_total_lines_of_code": "total lines of code in the project codebase",
        "project_deployment_target": "where the project is deployed",
    }


# ─────────────────────────────────────────────────────────────────
# Domain 3: Corporate knowledge (10 beliefs)
# ─────────────────────────────────────────────────────────────────


def _add_corporate_knowledge(net: HierarchicalNetwork) -> dict[str, str]:
    """Add corporate-knowledge beliefs and return their descriptions."""
    # KNOW: documented company facts
    net.add_memory(_strong_gaussian("company_employee_count", value=450.0))
    net.add_memory(_strong_gaussian("company_main_office_floor_count", value=12.0))
    net.add_memory(_strong_gaussian("company_meeting_room_capacity", value=10.0))
    net.add_concept(
        _strong_categorical(
            "company_primary_industry",
            top="software",
            others=["hardware", "consulting", "media", "finance"],
        )
    )

    # UNCERTAIN: known approximately
    net.add_memory(_weak_gaussian("company_annual_revenue_millions_usd", value=85.0))
    net.add_concept(
        _weak_categorical(
            "company_remote_work_policy",
            options=["fully_remote", "hybrid", "in_office", "flexible"],
        )
    )

    # UNKNOWN: nobody bothered to record
    net.add_memory(_no_evidence_gaussian("company_average_tenure_years"))
    net.add_concept(
        _no_evidence_categorical(
            "company_primary_competitor",
            options=["acme_corp", "globex", "initech", "umbrella", "stark_industries"],
        )
    )
    net.add_memory(_no_evidence_gaussian("company_founding_year"))
    net.add_concept(
        _no_evidence_categorical(
            "company_legal_structure",
            options=["c_corp", "s_corp", "llc", "partnership", "nonprofit"],
        )
    )

    return {
        "company_employee_count": "total number of employees at the company",
        "company_main_office_floor_count": "number of floors in the company's main office",
        "company_meeting_room_capacity": "typical capacity of a company meeting room",
        "company_primary_industry": "company's primary industry sector",
        "company_annual_revenue_millions_usd": "company's annual revenue in millions of USD",
        "company_remote_work_policy": "company's remote work policy",
        "company_average_tenure_years": "company's average employee tenure in years",
        "company_primary_competitor": "company's primary competitor",
        "company_founding_year": "year the company was founded",
        "company_legal_structure": "company's legal corporate structure",
    }


# ─────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────


def build_test_network() -> tuple[HierarchicalNetwork, dict[str, str]]:
    """
    Build a HierarchicalNetwork populated with hand-authored beliefs
    across three domains (user / project / corporate).

    Returns the populated network and a descriptions dict suitable for
    passing to BeliefRetriever.

    Total: 30 beliefs. Roughly even split:
      - 12 KNOW       (4 per domain, mix of Gaussian and Categorical)
      - 6 UNCERTAIN   (2 per domain)
      - 12 UNKNOWN    (4 per domain)
    """
    net = HierarchicalNetwork()
    descriptions: dict[str, str] = {}
    descriptions.update(_add_user_preferences(net))
    descriptions.update(_add_project_state(net))
    descriptions.update(_add_corporate_knowledge(net))
    return net, descriptions
