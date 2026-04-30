"""
Gated generation — calibrated LLM responses.

Phase 3b.2. Wraps a LocalLLMClient with Calibra's calibrated-query layer
so that the LLM only generates when the brain has reliable evidence,
and refuses outright when the brain has nothing to say.

The integration:

    user question
       │
       ▼
    BeliefRetriever.find()  ← embedding similarity
       │
       │  top_score < threshold? ──► UNKNOWN: refuse, don't call LLM
       │
       ▼
    calibrated_query()      ← Calibra's KNOW/UNCERTAIN/UNKNOWN
       │
       ├─ KNOW      ──► call LLM with belief value as ground truth
       ├─ UNCERTAIN ──► call LLM with hedging instruction
       └─ UNKNOWN   ──► refuse, don't call LLM

This is the "architectural anti-hallucination layer" described in the
calibration module's docstring, but now actually wired to a generator.

Usage:
    from brain.core.hierarchy import HierarchicalNetwork
    from brain.core.belief import Belief
    from brain.llm.client import LocalLLMClient
    from brain.llm.belief_retrieval import BeliefRetriever
    from brain.llm.gated_generation import GatedGenerator

    net = HierarchicalNetwork()
    net.add_memory(Belief(name="user_age", mu=30.0, tau=1.0, n_updates=5))
    # ... populate more beliefs ...

    llm = LocalLLMClient()
    retriever = BeliefRetriever(net, descriptions={...})
    gen = GatedGenerator(llm, net, retriever, threshold=0.40)

    result = gen.answer("how old is the user?")
    # result.state == 'KNOW'
    # result.response == "The user is 30 years old."
    # result.belief_used == "user_age"
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.calibration import (
    calibrated_query,
    CalibrationResult,
    KnowledgeState,
)


DEFAULT_THRESHOLD = 0.40
DEFAULT_REFUSAL = "I don't have reliable information about that."


@dataclass
class GatedGenerationResult:
    """Outcome of one GatedGenerator.answer() call."""
    state: str
    response: str
    belief_used: Optional[str]
    belief_score: Optional[float]
    calibration: Optional[CalibrationResult]
    llm_response: Optional[object]
    refused: bool

    def __repr__(self) -> str:
        return (
            f"GatedGenerationResult(state={self.state!r}, "
            f"belief_used={self.belief_used!r}, refused={self.refused})"
        )


def belief_value_str(belief) -> str:
    """
    Return a human-readable value string for a belief, suitable for
    inclusion in an LLM prompt as ground truth.
    """
    if isinstance(belief, CategoricalBelief):
        if not belief.alphas:
            return "unknown"
        top = max(belief.alphas.items(), key=lambda kv: kv[1])
        return top[0]
    if isinstance(belief, Belief):
        if abs(belief.mu - round(belief.mu)) < 1e-6:
            return str(int(round(belief.mu)))
        return f"{belief.mu:.2f}"
    return "unknown"


class GatedGenerator:
    """
    Calibrated LLM generator. Routes responses through Calibra so the
    LLM only speaks when the brain has reliable evidence.
    """

    def __init__(
        self,
        llm_client,
        network,
        retriever,
        threshold: float = DEFAULT_THRESHOLD,
        refusal_text: str = DEFAULT_REFUSAL,
    ):
        self.llm = llm_client
        self.network = network
        self.retriever = retriever
        self.threshold = threshold
        self.refusal_text = refusal_text

    def answer(self, question: str) -> GatedGenerationResult:
        """Answer a question through the calibrated gate."""
        matches = self.retriever.find(question, top_k=1)

        if not matches:
            return self._refuse(None, None, None, "no beliefs in network")

        top = matches[0]

        if top.score < self.threshold:
            return self._refuse(
                None, top.score, None,
                f"top match {top.name!r} scored {top.score:.3f} < threshold",
            )

        cal = calibrated_query(self.network, top.name, value=None)

        if cal.state == KnowledgeState.UNKNOWN:
            return self._refuse(top.name, top.score, cal, cal.reasoning)

        belief = self.network.network.beliefs[top.name]
        value_str = belief_value_str(belief)

        if cal.state == KnowledgeState.KNOW:
            messages = self._build_know_messages(top, value_str, question)
            state_str = "KNOW"
        else:  # UNCERTAIN
            messages = self._build_uncertain_messages(top, value_str, cal, question)
            state_str = "UNCERTAIN"

        llm_response = self.llm.chat(messages)
        return GatedGenerationResult(
            state=state_str,
            response=llm_response.text,
            belief_used=top.name,
            belief_score=top.score,
            calibration=cal,
            llm_response=llm_response,
            refused=False,
        )

    def _refuse(self, belief_used, belief_score, calibration, reason):
        """Build a refusal result without invoking the LLM."""
        return GatedGenerationResult(
            state="UNKNOWN",
            response=self.refusal_text,
            belief_used=belief_used,
            belief_score=belief_score,
            calibration=calibration,
            llm_response=None,
            refused=True,
        )

    def _build_know_messages(self, match, value_str, question):
        """KNOW branch — LLM gets the belief value as ground truth."""
        topic = match.description
        return [
            {
                "role": "system",
                "content": (
                    f"You are a concise assistant. You have reliable information: "
                    f"the value of '{topic}' is {value_str}. "
                    f"Answer the user's question using this information directly. "
                    f"Do not hedge."
                ),
            },
            {"role": "user", "content": question},
        ]

    def _build_uncertain_messages(self, match, value_str, cal, question):
        """UNCERTAIN branch — LLM is told to hedge."""
        topic = match.description
        return [
            {
                "role": "system",
                "content": (
                    f"You are a concise assistant. You have weak evidence about "
                    f"'{topic}': best guess is {value_str}, but confidence is "
                    f"low ({cal.confidence:.2f}). Hedge your answer accordingly — "
                    f"use phrases like 'I think', 'probably', or 'I'm not sure but'. "
                    f"Do not present this as a confident fact."
                ),
            },
            {"role": "user", "content": question},
        ]
