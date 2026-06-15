"""Phase 5.1 — extraction layer tests.

Covers Triple validation, MockExtractor, RegexExtractor patterns, LLM
adapter stubs, and pipeline.observe_text integration with a real
HierarchicalNetwork via MockExtractor.
"""

import pytest

from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork
from brain.extraction import (
    ExtractionResult,
    Extractor,
    GenericLLMExtractor,
    MockExtractor,
    OllamaExtractor,
    OpusExtractor,
    RegexExtractor,
    Triple,
    observe_text,
)

# ============================================================
# Triple dataclass (3 tests)
# ============================================================


def test_triple_construction_with_all_fields():
    t = Triple(
        subject="user",
        predicate="is_a",
        object="engineer",
        confidence=0.9,
        source_text="I am an engineer",
    )
    assert t.subject == "user"
    assert t.predicate == "is_a"
    assert t.object == "engineer"
    assert t.confidence == 0.9
    assert t.source_text == "I am an engineer"


def test_triple_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        Triple(subject="x", predicate="p", object="o", confidence=1.5)
    with pytest.raises(ValueError):
        Triple(subject="x", predicate="p", object="o", confidence=-0.1)


def test_triple_rejects_empty_fields():
    with pytest.raises(ValueError):
        Triple(subject="", predicate="p", object="o", confidence=0.5)
    with pytest.raises(ValueError):
        Triple(subject="x", predicate="", object="o", confidence=0.5)
    with pytest.raises(ValueError):
        Triple(subject="x", predicate="p", object="", confidence=0.5)


# ============================================================
# MockExtractor (2 tests)
# ============================================================


def test_mock_extractor_returns_seeded_triples():
    seed = [Triple(subject="user", predicate="is_a", object="dev", confidence=0.9)]
    m = MockExtractor(triples=seed)
    out = m.extract("anything at all")
    assert len(out) == 1
    assert out[0].object == "dev"


def test_mock_extractor_empty_default():
    m = MockExtractor()
    assert m.extract("hello world") == []
    assert m.extract("") == []


# ============================================================
# RegexExtractor (5 tests)
# ============================================================


def test_regex_first_person_is_a():
    r = RegexExtractor()
    out = r.extract("I am a software engineer.")
    assert any(
        t.subject == "user" and t.predicate == "is_a" and "software engineer" in t.object.lower()
        for t in out
    )


def test_regex_my_name_is():
    r = RegexExtractor()
    out = r.extract("My name is Alice.")
    names = [t for t in out if t.predicate == "name"]
    assert names and names[0].object == "Alice"


def test_regex_works_at():
    r = RegexExtractor()
    out = r.extract("Bob works at Acme.")
    matches = [t for t in out if t.predicate == "works_at"]
    assert matches
    assert matches[0].subject.lower() == "bob"
    assert "acme" in matches[0].object.lower()


def test_regex_lives_in():
    r = RegexExtractor()
    out = r.extract("Carol lives in Paris.")
    matches = [t for t in out if t.predicate == "lives_in"]
    assert matches
    assert "paris" in matches[0].object.lower()


def test_regex_likes():
    r = RegexExtractor()
    out = r.extract("Dave likes jazz.")
    matches = [t for t in out if t.predicate == "likes"]
    assert matches
    assert "jazz" in matches[0].object.lower()


# ============================================================
# LLM adapter stubs (3 tests)
# ============================================================


def test_opus_extractor_raises_not_implemented():
    e = OpusExtractor()
    with pytest.raises(NotImplementedError):
        e.extract("text")


def test_ollama_extractor_is_wired_import():
    e = OllamaExtractor()
    assert hasattr(e, "extract")
    assert callable(e.extract)


def test_generic_llm_extractor_raises_not_implemented():
    e = GenericLLMExtractor(llm_fn=lambda p: "")
    with pytest.raises(NotImplementedError):
        e.extract("text")


# ============================================================
# pipeline.observe_text integration (2 tests)
# ============================================================


def test_observe_text_filters_low_confidence():
    network = HierarchicalNetwork(BeliefNetwork())
    triples = [
        Triple(subject="user", predicate="is_a", object="engineer", confidence=0.9),
        Triple(subject="user", predicate="likes", object="jazz", confidence=0.3),
    ]
    extractor = MockExtractor(triples=triples)
    result = observe_text(network, "anything", extractor, min_confidence=0.6)

    assert isinstance(result, ExtractionResult)
    assert len(result.extracted) == 2
    assert len(result.accepted) == 1
    assert len(result.rejected) == 1
    assert result.accepted[0].confidence >= 0.6
    assert result.rejected[0].confidence < 0.6


def test_observe_text_writes_to_network():
    network = HierarchicalNetwork(BeliefNetwork())
    triples = [
        Triple(subject="user", predicate="job", object="engineer", confidence=0.9),
    ]
    extractor = MockExtractor(triples=triples)

    pre_size = len(network.network.beliefs)
    result = observe_text(network, "I work as an engineer.", extractor, min_confidence=0.5)
    post_size = len(network.network.beliefs)

    assert len(result.accepted) == 1
    assert post_size > pre_size, "Network should have grown by at least one belief"
    assert len(result.observations) == 1
