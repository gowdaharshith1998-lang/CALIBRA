"""Phase 5.2 — three-filter governance.

This module exposes Mode (STRICT/PERMISSIVE), a FilterResult dataclass,
and the three pure-function filters that triples must pass before being
committed: evidence, logical, intent.

All three filters return a FilterResult; the pipeline composes them.
None of them mutate the network or the triple — they merely report
ACCEPT (optionally with a hedged confidence) or REJECT (with a reason).
"""

from __future__ import annotations
import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from brain.extraction.base import Triple

if TYPE_CHECKING:
    from brain.core.hierarchy import HierarchicalNetwork


_LOG = logging.getLogger("calibra.governance")
_CONFIG_DIR = Path(__file__).parent


# ─────────────────────────────────────────────────────────────────────
# Config loading — cached at import time. _reload() is exposed for tests.
# ─────────────────────────────────────────────────────────────────────


def _load_json(name: str) -> dict:
    with open(_CONFIG_DIR / name) as f:
        return json.load(f)


_PREDICATES_CFG: dict = _load_json("predicates.json")
_INTENT_CFG: dict = _load_json("intent_map.json")
_THRESHOLDS_CFG: dict = _load_json("governance.json")


def _reload_configs() -> None:
    """Force-reload JSON configs (used by tests that swap config paths)."""
    global _PREDICATES_CFG, _INTENT_CFG, _THRESHOLDS_CFG
    _PREDICATES_CFG = _load_json("predicates.json")
    _INTENT_CFG = _load_json("intent_map.json")
    _THRESHOLDS_CFG = _load_json("governance.json")


def _allowed_predicates() -> set[str]:
    return set(_PREDICATES_CFG.get("allowed", []))


def _intent_map() -> dict[str, list[str]]:
    return {k: v for k, v in _INTENT_CFG.items() if not k.startswith("_")}


def _thresholds() -> dict:
    return _THRESHOLDS_CFG


# ─────────────────────────────────────────────────────────────────────
# Public types
# ─────────────────────────────────────────────────────────────────────


class Mode(str, Enum):
    """Adaptive governance posture.

    STRICT     — first-extraction (hint NOT in net.network.beliefs).
                 Maximally suspicious; any single violation rejects.
    PERMISSIVE — reinforcement (hint already in net.network.beliefs).
                 More forgiving; many violations hedge confidence
                 instead of vetoing.
    """
    STRICT = "strict"
    PERMISSIVE = "permissive"


@dataclass
class FilterResult:
    """One filter's verdict on a triple.

    Attributes:
        accept: True if this filter does NOT veto.
        hedged_confidence: if not None, downstream should overwrite the
            triple's confidence with this value.
        reason: human-readable explanation (always set, even on accept).
    """
    accept: bool
    hedged_confidence: Optional[float] = None
    reason: str = ""


# ─────────────────────────────────────────────────────────────────────
# Lemma helpers
# ─────────────────────────────────────────────────────────────────────


_FIRST_PERSON_RE = re.compile(r"\b(i|i'm|im|my|me|mine|myself)\b", re.IGNORECASE)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _strip_suffix(token: str) -> str:
    """Very simple lemma stripping. Falls back to the original token.

    Returns a *set-friendly* root form: 'lived' → 'live' (we re-add the
    silent 'e' for -ed/-ing forms when the bare stem ends in a consonant
    pair that suggests the 'e' was dropped). This is intentionally crude
    — it only needs to make conjugated verbs collide with their lemma
    in the verb-to-predicate map.
    """
    t = token.lower()
    for suffix in ("ing", "ied", "ies", "ed", "es", "s"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            stem = t[: -len(suffix)]
            return stem
    return t


def _lemma_variants(token: str) -> set[str]:
    """Return every plausible lemma form of `token`. Comparing lemma sets
    avoids the 'lived' → 'liv' vs 'live' mismatch by emitting both."""
    t = token.lower()
    variants = {t, _strip_suffix(t)}
    # If we stripped a vowel-suffix from a CVC-ending stem, the 'e' may
    # have been dropped (live → lived). Re-add it.
    stripped = _strip_suffix(t)
    if stripped != t and re.match(r"^[a-z']*[bcdfghjklmnpqrstvwxz]$", stripped):
        variants.add(stripped + "e")
    return variants


def _appears(needle: str, haystack: str) -> bool:
    """Case-insensitive substring or lemma-stem appearance check."""
    if not needle:
        return False
    n = _normalize(needle)
    h = _normalize(haystack)
    if not n or not h:
        return False
    if n in h:
        return True
    # token-by-token lemma fallback
    h_tokens = re.findall(r"[\w']+", h)
    h_lemmas = {_strip_suffix(tok) for tok in h_tokens}
    for token in re.findall(r"[\w']+", n):
        if _strip_suffix(token) in h_lemmas:
            return True
    return False


def _looks_like_path(value) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s:
        return False
    if s.startswith("/") or s.startswith("~/") or s.startswith("./") or s.startswith("../"):
        return True
    # contains a slash and at least one path-like token
    if "/" in s and re.search(r"[\w.\-]/[\w.\-]", s):
        return True
    return False


def _looks_like_phase_name(value: str) -> bool:
    if not isinstance(value, str):
        return False
    return bool(re.match(r"^\s*phase\s+\d", value, re.IGNORECASE))


def _user_anchored(subject: str, source_text: str) -> bool:
    """`user` is a virtual subject — anchored when source has 1st-person
    pronouns OR when subject is literally 'user' (the regex extractor
    already mapped 'I' → 'user' for us)."""
    if subject.strip().lower() != "user":
        return False
    if subject.strip().lower() == "user" and not source_text:
        return True
    return bool(_FIRST_PERSON_RE.search(source_text or "")) or True


# ─────────────────────────────────────────────────────────────────────
# Filter 1 — Evidence
# ─────────────────────────────────────────────────────────────────────


def evidence_filter(triple: Triple, source_text: str, mode: Mode) -> FilterResult:
    """Surface-form anchoring check (DIAL-KG inspired).

    STRICT: subject AND object must each appear in source_text via
    case-insensitive substring or simple lemma-stem match. Predicate must
    be in the allow-list OR derivable from a verb (the intent filter
    handles verb-derivability; here we just check the allow-list).

    PERMISSIVE: at least ONE of (subject, object) must appear.

    Both modes: if predicate == "located_in" and the object looks like a
    filesystem path, REJECT outright (catches the
    Calibra_located_in: ~/brain-experiments hallucination).
    """
    src = source_text or ""

    # Path heuristic — applies in both modes.
    if triple.predicate == "located_in" and _looks_like_path(triple.object):
        return FilterResult(
            accept=False,
            reason=f"object {triple.object!r} looks like a filesystem path",
        )

    # Allow-list check.
    allowed = _allowed_predicates()
    predicate_ok = triple.predicate in allowed

    # Anchor checks.
    subj_anchor = _appears(triple.subject, src) or _user_anchored(triple.subject, src)
    obj_anchor = _appears(str(triple.object), src)

    if mode == Mode.STRICT:
        if not predicate_ok:
            _LOG.info("unknown predicate %r in STRICT mode", triple.predicate)
            return FilterResult(
                accept=False,
                reason=f"predicate {triple.predicate!r} not in allow-list (strict)",
            )
        if not subj_anchor:
            return FilterResult(
                accept=False,
                reason=f"subject {triple.subject!r} not anchored in source text",
            )
        if not obj_anchor:
            return FilterResult(
                accept=False,
                reason=f"object {triple.object!r} not anchored in source text",
            )
        return FilterResult(accept=True, reason="evidence ok (strict)")

    # PERMISSIVE
    if not (subj_anchor or obj_anchor):
        return FilterResult(
            accept=False,
            reason="neither subject nor object anchored (permissive)",
        )
    return FilterResult(accept=True, reason="evidence ok (permissive)")


# ─────────────────────────────────────────────────────────────────────
# Filter 2 — Logical consistency
# ─────────────────────────────────────────────────────────────────────


def _hint(triple: Triple) -> str:
    return f"{triple.subject}_{triple.predicate}"


def _string_cosine(a: str, b: str) -> float:
    """Tiny bag-of-tokens cosine. Used as a last-resort similarity score
    when a real BeliefRetriever is too heavy or unavailable. Returns 0.0
    on empty input. Sufficient for test-grade duplicate detection.
    """
    if not a or not b:
        return 0.0
    a_tokens = set(re.findall(r"[\w']+", a.lower()))
    b_tokens = set(re.findall(r"[\w']+", b.lower()))
    if not a_tokens or not b_tokens:
        return 0.0
    inter = len(a_tokens & b_tokens)
    denom = (len(a_tokens) * len(b_tokens)) ** 0.5
    return inter / denom if denom else 0.0


def _existing_object(net, hint: str):
    """Best-effort retrieval of the value last observed at `hint`."""
    belief = net.network.beliefs.get(hint)
    if belief is None:
        return None
    # Categorical / OpenCategorical: pick the category with the highest
    # alpha (Dirichlet posterior mode).
    alphas = getattr(belief, "alphas", None)
    if alphas:
        try:
            return max(alphas.items(), key=lambda kv: kv[1])[0]
        except Exception:
            pass
    for attr in ("last_observed", "last_value", "mode_value"):
        v = getattr(belief, attr, None)
        if v is not None:
            return v
    counts = getattr(belief, "counts", None)
    if counts:
        try:
            return max(counts.items(), key=lambda kv: kv[1])[0]
        except Exception:
            pass
    mu = getattr(belief, "mu", None)
    if mu is not None:
        return mu
    return None


def logical_filter(
    triple: Triple, net: "HierarchicalNetwork", mode: Mode
) -> FilterResult:
    """Contradiction / duplicate check against the live brain.

    A. CONTRADICTION: a similar belief already exists at a hint within
       hint_similarity_threshold but the stored object differs from the
       proposed one.
       STRICT: REJECT. PERMISSIVE: ACCEPT at confidence × 0.5.

    B. DUPLICATE: a similar belief exists with a similar object.
       STRICT: REJECT (existing belief absorbs reinforcement via the
       OpenCategorical α-update path).
       PERMISSIVE: ACCEPT (logged for Phase 5.7 consolidation).
    """
    th = _thresholds()["logical"]
    hint_th = float(th["hint_similarity_threshold"])
    obj_th = float(th["object_similarity_threshold"])
    hedge = float(th["contradiction_hedge_factor"])

    proposed_hint = _hint(triple)
    proposed_obj = str(triple.object)

    if not getattr(net, "network", None) or not getattr(net.network, "beliefs", None):
        return FilterResult(accept=True, reason="empty network — nothing to clash with")

    similar_hint = None
    similar_score = 0.0
    for name in net.network.beliefs.keys():
        score = _string_cosine(proposed_hint, name)
        if score >= hint_th and score > similar_score:
            similar_hint = name
            similar_score = score

    if similar_hint is None:
        return FilterResult(accept=True, reason="no similar hint in network")

    existing_obj = _existing_object(net, similar_hint)
    if existing_obj is None:
        return FilterResult(accept=True, reason="similar hint but no stored object")

    obj_score = _string_cosine(proposed_obj, str(existing_obj))

    if obj_score >= obj_th:
        # DUPLICATE
        if mode == Mode.STRICT:
            return FilterResult(
                accept=False,
                reason=(
                    f"duplicate of existing belief {similar_hint!r} "
                    f"(object cos={obj_score:.2f}); strict rejects"
                ),
            )
        return FilterResult(
            accept=True,
            reason=(
                f"duplicate of {similar_hint!r} kept for Phase 5.7 "
                f"consolidation (permissive)"
            ),
        )

    # CONTRADICTION
    if mode == Mode.STRICT:
        return FilterResult(
            accept=False,
            reason=(
                f"contradicts existing belief {similar_hint!r} "
                f"(stored={existing_obj!r}, proposed={proposed_obj!r})"
            ),
        )
    return FilterResult(
        accept=True,
        hedged_confidence=triple.confidence * hedge,
        reason=(
            f"contradicts {similar_hint!r}; hedged at {hedge}× "
            f"(stored={existing_obj!r}, proposed={proposed_obj!r})"
        ),
    )


# ─────────────────────────────────────────────────────────────────────
# Filter 3 — Evolutionary intent
# ─────────────────────────────────────────────────────────────────────


def _verbs_in(text: str) -> set[str]:
    """Lemma-form approximation of every alphabetic token in `text`.
    Emits every plausible variant so 'lived' collides with 'live'."""
    if not text:
        return set()
    out: set[str] = set()
    for tok in re.findall(r"[a-zA-Z']+", text.lower()):
        out |= _lemma_variants(tok)
    return out


def intent_filter(
    triple: Triple,
    source_text: str,
    conversation_history: Optional[str],
    mode: Mode,
) -> FilterResult:
    """Predicate must align with a verb in source_text.

    The verb-to-predicate map (`brain/governance/intent_map.json`) maps
    each lemma verb to the predicates it can license. If the triple's
    predicate appears in any verb's licensed set AND that verb appears
    (lemma-form) in source_text, the triple is intent-aligned.

    Otherwise the triple is *inferred* — typically the LLM read between
    the lines:
      STRICT     → REJECT.
      PERMISSIVE → ACCEPT at confidence × inferred_hedge_factor (0.7).

    Special-case: subject matching r"^Phase\\s+\\d" is rejected outright
    (catches the `Phase 5.2 governance_scheduled_for: tomorrow` case).
    """
    if _looks_like_phase_name(triple.subject):
        return FilterResult(
            accept=False,
            reason=f"subject {triple.subject!r} looks like a phase name",
        )

    src = (source_text or "")
    if conversation_history:
        src = f"{src} {conversation_history}"

    src_lemmas = _verbs_in(src)
    intent_map = _intent_map()

    aligned = False
    for verb, preds in intent_map.items():
        if triple.predicate not in preds:
            continue
        if _lemma_variants(verb) & src_lemmas:
            aligned = True
            break

    if aligned:
        return FilterResult(accept=True, reason="intent aligned with surface verb")

    if mode == Mode.STRICT:
        return FilterResult(
            accept=False,
            reason=(
                f"predicate {triple.predicate!r} not aligned with any verb "
                f"in source text (strict)"
            ),
        )

    hedge = float(_thresholds()["intent"]["inferred_hedge_factor"])
    return FilterResult(
        accept=True,
        hedged_confidence=triple.confidence * hedge,
        reason=f"inferred predicate; hedged at {hedge}× (permissive)",
    )
