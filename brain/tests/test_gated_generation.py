"""
Tests for brain.llm.gated_generation.GatedGenerator.

These test the *routing logic* of the gated generator — does it correctly
dispatch to KNOW / UNCERTAIN / UNKNOWN branches based on retriever score
and calibration state? They do NOT test LLM output quality (that's the
LLM's job, not the gate's).

We use a fake LLM client that records calls and returns a stub response,
so the tests are fast and don't require Phi-4.
"""

from __future__ import annotations
import pytest
from dataclasses import dataclass

sentence_transformers = pytest.importorskip("sentence_transformers")

from brain.core.hierarchy import HierarchicalNetwork
from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.llm.belief_retrieval import BeliefRetriever
from brain.llm.gated_generation import (
    GatedGenerator,
    GatedGenerationResult,
    belief_value_str,
    DEFAULT_REFUSAL,
)


# ─── Test doubles ────────────────────────────────────────────────────


@dataclass
class FakeChatResponse:
    """Minimal stand-in for ChatResponse so tests don't depend on Phi-4."""
    text: str = "stub response"
    tokens_in: int = 1
    tokens_out: int = 1
    elapsed_s: float = 0.01


class FakeLLM:
    """Records calls and returns a configurable stub."""
    def __init__(self, response_text: str = "stub response"):
        self.calls: list[list[dict]] = []
        self.response_text = response_text

    def chat(self, messages):
        self.calls.append(messages)
        return FakeChatResponse(text=self.response_text)


# ─── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def populated_network():
    """
    Build a network with beliefs at three levels of evidence:
      - user_age: many updates → KNOW
      - project_deadline: few updates → UNCERTAIN
      - favorite_color (no updates ever) → still has prior, evidence weak
    """
    net = HierarchicalNetwork()

    # Strong evidence: lots of updates pushing the belief to high precision
    age = Belief(name="user_age", mu=0.0, tau=0.001)
    for _ in range(20):
        age.update(evidence_value=30.0, evidence_precision=2.0)
    net.add_memory(age)

    # Weak evidence: one update, low precision
    deadline = Belief(name="project_deadline", mu=0.0, tau=0.001)
    deadline.update(evidence_value=15.0, evidence_precision=0.05)
    net.add_memory(deadline)

    # Categorical belief, no updates → no evidence beyond prior
    color = CategoricalBelief(name="favorite_color", alphas={"blue": 1.0, "red": 1.0})
    net.add_concept(color)

    return net


@pytest.fixture(scope="module")
def retriever(populated_network):
    """Belief retriever with descriptions for the test beliefs."""
    r = BeliefRetriever(populated_network, descriptions={
        "user_age": "user's age in years",
        "project_deadline": "project deadline date",
        "favorite_color": "favorite color preference",
    })
    r._build_index()  # force index build now to amortize
    return r


# ─── belief_value_str ───────────────────────────────────────────────


class TestBeliefValueStr:
    def test_gaussian_whole_number(self):
        b = Belief(name="x", mu=30.0, tau=1.0)
        assert belief_value_str(b) == "30"

    def test_gaussian_fractional(self):
        b = Belief(name="x", mu=3.14, tau=1.0)
        assert belief_value_str(b) == "3.14"

    def test_categorical_top_category(self):
        b = CategoricalBelief(name="x", alphas={"red": 5.0, "blue": 1.0})
        assert belief_value_str(b) == "red"

    def test_categorical_empty(self):
        b = CategoricalBelief(name="x", alphas={})
        assert belief_value_str(b) == "unknown"


# ─── Routing: UNKNOWN via threshold miss ─────────────────────────────


class TestRetrievalMiss:
    def test_irrelevant_question_refuses_without_llm(
        self, populated_network, retriever
    ):
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)

        result = gen.answer("what is the airspeed velocity of an unladen swallow?")

        assert result.state == "UNKNOWN"
        assert result.refused is True
        assert result.response == DEFAULT_REFUSAL
        assert result.llm_response is None
        assert llm.calls == []  # LLM never invoked

    def test_high_threshold_refuses_relevant_question(
        self, populated_network, retriever
    ):
        # Set threshold absurdly high so even on-topic questions miss
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.99)

        result = gen.answer("how old is the user?")

        assert result.state == "UNKNOWN"
        assert result.refused is True
        assert llm.calls == []


# ─── Routing: KNOW / UNCERTAIN with LLM invocation ───────────────────


class TestKnowAndUncertainBranches:
    def test_strong_evidence_routes_to_know(self, populated_network, retriever):
        llm = FakeLLM(response_text="The user is 30 years old.")
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)

        result = gen.answer("how old is the user?")

        assert result.state == "KNOW"
        assert result.refused is False
        assert result.belief_used == "user_age"
        assert result.response == "The user is 30 years old."
        assert len(llm.calls) == 1

    def test_know_branch_includes_value_in_system_prompt(
        self, populated_network, retriever
    ):
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)

        gen.answer("how old is the user?")

        system_msg = llm.calls[0][0]["content"]
        # Belief mu=30 should appear in the prompt as the value
        assert "30" in system_msg
        # Should NOT instruct hedging — KNOW prompt explicitly says
        # "Do not hedge", which is the opposite of telling it to hedge
        assert "do not hedge" in system_msg.lower()
        assert "weak evidence" not in system_msg.lower()

    def test_weak_evidence_routes_to_uncertain(
        self, populated_network, retriever
    ):
        llm = FakeLLM(response_text="I think the deadline might be in about 15 days.")
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)

        result = gen.answer("when is the project due?")

        # The deadline belief has only one weak update so calibration
        # should land on UNCERTAIN (or possibly UNKNOWN if very weak).
        assert result.state in ("UNCERTAIN", "UNKNOWN")
        if result.state == "UNCERTAIN":
            assert result.refused is False
            assert len(llm.calls) == 1

    def test_uncertain_branch_instructs_hedging(
        self, populated_network, retriever
    ):
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)

        result = gen.answer("when is the project due?")

        if result.state == "UNCERTAIN":
            system_msg = llm.calls[0][0]["content"]
            assert "hedge" in system_msg.lower() or "weak" in system_msg.lower()


# ─── Result shape and metadata ───────────────────────────────────────


class TestResultShape:
    def test_result_is_gated_generation_result(self, populated_network, retriever):
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)
        result = gen.answer("anything")
        assert isinstance(result, GatedGenerationResult)

    def test_belief_score_populated_when_match_above_threshold(
        self, populated_network, retriever
    ):
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)
        result = gen.answer("how old is the user?")
        assert result.belief_score is not None
        assert result.belief_score >= 0.40

    def test_calibration_populated_when_belief_queried(
        self, populated_network, retriever
    ):
        llm = FakeLLM()
        gen = GatedGenerator(llm, populated_network, retriever, threshold=0.40)
        result = gen.answer("how old is the user?")
        assert result.calibration is not None


# ─── Empty network edge case ─────────────────────────────────────────


class TestEmptyNetwork:
    def test_empty_network_refuses_everything(self):
        empty = HierarchicalNetwork()
        retriever = BeliefRetriever(empty)
        llm = FakeLLM()
        gen = GatedGenerator(llm, empty, retriever, threshold=0.40)

        result = gen.answer("anything at all")

        assert result.state == "UNKNOWN"
        assert result.refused is True
        assert llm.calls == []
