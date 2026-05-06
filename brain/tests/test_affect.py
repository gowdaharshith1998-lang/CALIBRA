"""Tests for ``brain.affect`` — valence/arousal registry."""

import json
from pathlib import Path

import pytest

from brain.affect.persistence import load_registry, save_registry
from brain.affect.registry import AffectRegistry, AffectTag


def test_affect_tag_valence_range_validation():
    with pytest.raises(ValueError):
        AffectTag(valence=-1.1, arousal=0.5)


def test_affect_tag_arousal_range_validation():
    with pytest.raises(ValueError):
        AffectTag(valence=0.0, arousal=1.01)


def test_affect_tag_immutable():
    tag = AffectTag(0.5, 0.5)
    with pytest.raises(AttributeError):
        tag.valence = 0.0  # type: ignore[misc]


def test_registry_starts_empty():
    r = AffectRegistry()
    assert r.all_tagged() == {}


def test_registry_tag_and_get():
    r = AffectRegistry()
    r.tag("b1", 0.3, 0.8)
    t = r.get("b1")
    assert t.valence == pytest.approx(0.3)
    assert t.arousal == pytest.approx(0.8)


def test_registry_get_returns_neutral_for_untagged():
    r = AffectRegistry()
    assert r.get("missing") == AffectTag(0.0, 0.0)


def test_registry_has_tag_correct():
    r = AffectRegistry()
    assert not r.has_tag("x")
    r.tag("x", 0.0, 0.0)
    assert r.has_tag("x")


def test_registry_by_arousal_descending():
    r = AffectRegistry()
    r.tag("a", 0.0, 0.2)
    r.tag("b", 0.0, 0.9)
    ordered = r.by_arousal_descending()
    assert [x[0] for x in ordered] == ["b", "a"]


def test_registry_by_valence_magnitude():
    r = AffectRegistry()
    r.tag("a", 0.3, 0.0)
    r.tag("b", -0.9, 0.0)
    ordered = r.by_valence_magnitude()
    assert ordered[0][0] == "b"


def test_registry_persistence_roundtrip(tmp_path: Path):
    r = AffectRegistry()
    r.tag("g1", -0.7, 0.4)
    path = tmp_path / "aff.json"
    save_registry(r, path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["g1"]["valence"] == -0.7
    r2 = load_registry(path)
    assert r2.get("g1") == AffectTag(-0.7, 0.4)
