"""
Tests for brain.llm.test_beliefs.build_test_network.

Verifies the test fixture is well-formed: correct count of beliefs,
correct distribution across domains, and that each evidence-level tier
actually produces the intended KnowledgeState when passed through
calibrated_query.
"""

from __future__ import annotations

import pytest

from brain.core.calibration import KnowledgeState, calibrated_query
from brain.llm.test_beliefs import build_test_network


@pytest.fixture(scope="module")
def network_and_descs():
    return build_test_network()


@pytest.fixture(scope="module")
def network(network_and_descs):
    return network_and_descs[0]


@pytest.fixture(scope="module")
def descriptions(network_and_descs):
    return network_and_descs[1]


class TestNetworkShape:
    def test_has_30_beliefs(self, network):
        assert len(network.network.beliefs) == 30

    def test_has_user_beliefs(self, network):
        names = set(network.network.beliefs.keys())
        assert "user_age" in names
        assert "user_favorite_color" in names

    def test_has_project_beliefs(self, network):
        names = set(network.network.beliefs.keys())
        assert "project_team_size" in names
        assert "project_deployment_target" in names

    def test_has_corporate_beliefs(self, network):
        names = set(network.network.beliefs.keys())
        assert "company_employee_count" in names
        assert "company_legal_structure" in names

    def test_descriptions_match_beliefs(self, network, descriptions):
        belief_names = set(network.network.beliefs.keys())
        desc_names = set(descriptions.keys())
        assert belief_names == desc_names, (
            f"Mismatch: in network not in descs: {belief_names - desc_names}, "
            f"in descs not in network: {desc_names - belief_names}"
        )


class TestEvidenceLevels:
    """
    Verify each tier produces the intended KnowledgeState. If these fail,
    either the calibration thresholds shifted or the helper functions are
    no longer producing the intended evidence levels.
    """

    def test_strong_evidence_gaussian_is_know(self, network):
        result = calibrated_query(network, "user_age")
        assert result.state == KnowledgeState.KNOW, (
            f"Expected KNOW for strong evidence, got {result}"
        )

    def test_strong_evidence_categorical_is_know(self, network):
        result = calibrated_query(network, "user_primary_language")
        assert result.state == KnowledgeState.KNOW, (
            f"Expected KNOW for strong evidence, got {result}"
        )

    def test_no_evidence_gaussian_is_unknown(self, network):
        result = calibrated_query(network, "user_height_cm")
        assert result.state == KnowledgeState.UNKNOWN, (
            f"Expected UNKNOWN for zero evidence, got {result}"
        )

    def test_no_evidence_categorical_is_unknown(self, network):
        result = calibrated_query(network, "user_favorite_color")
        assert result.state == KnowledgeState.UNKNOWN, (
            f"Expected UNKNOWN for zero evidence, got {result}"
        )


class TestEachDomainHasMix:
    """Each domain should contribute beliefs at all three evidence levels."""

    def _state_counts(self, network, prefix):
        counts = {KnowledgeState.KNOW: 0, KnowledgeState.UNCERTAIN: 0, KnowledgeState.UNKNOWN: 0}
        for name in network.network.beliefs:
            if name.startswith(prefix):
                state = calibrated_query(network, name).state
                counts[state] += 1
        return counts

    def test_user_domain_has_know_and_unknown(self, network):
        counts = self._state_counts(network, "user_")
        assert counts[KnowledgeState.KNOW] >= 2
        assert counts[KnowledgeState.UNKNOWN] >= 2

    def test_project_domain_has_know_and_unknown(self, network):
        counts = self._state_counts(network, "project_")
        assert counts[KnowledgeState.KNOW] >= 2
        assert counts[KnowledgeState.UNKNOWN] >= 2

    def test_corporate_domain_has_know_and_unknown(self, network):
        counts = self._state_counts(network, "company_")
        assert counts[KnowledgeState.KNOW] >= 2
        assert counts[KnowledgeState.UNKNOWN] >= 2
