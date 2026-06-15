"""
Tests for brain.llm.belief_retrieval.BeliefRetriever.

These test the retriever's mechanical behavior (loading, indexing,
ranking, refresh, edge cases). They use sentence-transformers, so
they're skipped if it isn't installed.
"""

import pytest

sentence_transformers = pytest.importorskip("sentence_transformers")
numpy = pytest.importorskip("numpy")

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.llm.belief_retrieval import (
    BeliefMatch,
    BeliefRetriever,
    humanize_belief_name,
)


def make_test_network():
    """Build a small HierarchicalNetwork for testing."""
    net = HierarchicalNetwork()
    net.add_memory(Belief(name="user_pref_length", mu=200.0))
    net.add_memory(Belief(name="project_deadline", mu=15.0))
    net.add_concept(CategoricalBelief(name="favorite_color"))
    return net


class TestHumanizeBeliefName:
    def test_snake_case(self):
        assert humanize_belief_name("user_pref_length") == "user pref length"

    def test_kebab_case(self):
        assert humanize_belief_name("project-deadline") == "project deadline"

    def test_camel_case(self):
        assert humanize_belief_name("userPrefLength") == "user pref length"

    def test_already_lowercase(self):
        assert humanize_belief_name("color") == "color"

    def test_strips_whitespace(self):
        assert humanize_belief_name("  user_age  ") == "user age"


class TestRetrieverConstruction:
    def test_construct_does_not_load(self):
        net = make_test_network()
        r = BeliefRetriever(net)
        assert not r.is_loaded()

    def test_construct_with_descriptions(self):
        net = make_test_network()
        r = BeliefRetriever(
            net,
            descriptions={
                "user_pref_length": "user's preferred response length",
            },
        )
        assert r.descriptions["user_pref_length"] == "user's preferred response length"


class TestFind:
    """Use a single retriever across all .find() tests to amortize load time."""

    @pytest.fixture(scope="class")
    def retriever(self):
        net = make_test_network()
        r = BeliefRetriever(
            net,
            descriptions={
                "user_pref_length": "user's preferred response length",
                "project_deadline": "project deadline date when the work is due",
                "favorite_color": "favorite color",
            },
        )
        r._build_index()
        return r

    def test_returns_list(self, retriever):
        results = retriever.find("when is the deadline?")
        assert isinstance(results, list)

    def test_returns_belief_match_objects(self, retriever):
        results = retriever.find("when is the deadline?", top_k=1)
        assert len(results) >= 1
        assert isinstance(results[0], BeliefMatch)

    def test_results_have_required_fields(self, retriever):
        results = retriever.find("when is the deadline?", top_k=1)
        m = results[0]
        assert isinstance(m.name, str)
        assert isinstance(m.score, float)
        assert isinstance(m.description, str)
        assert m.layer in ("memory", "concept")

    def test_results_sorted_by_descending_score(self, retriever):
        results = retriever.find("anything", top_k=3)
        scores = [m.score for m in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_caps_results(self, retriever):
        results = retriever.find("anything", top_k=2)
        assert len(results) <= 2

    def test_top_k_larger_than_belief_count(self, retriever):
        results = retriever.find("anything", top_k=100)
        assert len(results) == 3

    def test_semantic_relevance_basic(self, retriever):
        # 'project deadline' question should rank project_deadline higher
        # than favorite_color. If this fails, the encoder is broken,
        # not our code.
        results = retriever.find("when is the project deadline?", top_k=3)
        names = [m.name for m in results]
        deadline_idx = names.index("project_deadline")
        color_idx = names.index("favorite_color")
        assert deadline_idx < color_idx


class TestRefresh:
    def test_refresh_picks_up_new_beliefs(self):
        net = make_test_network()
        r = BeliefRetriever(
            net,
            descriptions={
                "user_pref_length": "user's preferred response length",
                "project_deadline": "project deadline date",
                "favorite_color": "favorite color",
            },
        )
        r._build_index()
        initial_count = len(r._belief_names)

        net.add_memory(Belief(name="new_belief", mu=0.0))
        # Without refresh, retriever doesn't see it
        assert len(r._belief_names) == initial_count

        r.refresh()
        assert len(r._belief_names) == initial_count + 1
        assert "new_belief" in r._belief_names


class TestEmptyNetwork:
    def test_empty_network_returns_empty_results(self):
        net = HierarchicalNetwork()
        r = BeliefRetriever(net)
        results = r.find("anything")
        assert results == []
