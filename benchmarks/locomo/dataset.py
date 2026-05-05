"""LoCoMo dataset loader.

Canonical LoCoMo (2024 paper, Maharana et al. — "Evaluating Very
Long-Term Conversational Memory of LLM Agents") ships ~50 multi-session
conversations and ~1500 question-answer pairs. The dataset is hosted at
several locations (HuggingFace, the official GitHub release).

For the harness, we accept any file shaped:

    [
      {
        "conversation_id": "...",
        "turns": [{"role": "user"|"assistant", "text": "..."}, ...],
        "questions": [{"id": "...", "text": "...", "answer": "..."}]
      },
      ...
    ]

If the canonical dataset is not present at ~/.calibra/datasets/locomo/,
we honestly STOP rather than fabricating one. Tests use a synthetic
mini-dataset built by `synthetic_mini()`.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_DATASET_DIR = Path.home() / ".calibra" / "datasets" / "locomo"


@dataclass
class LocomoTurn:
    role: str
    text: str


@dataclass
class LocomoQuestion:
    id: str
    text: str
    answer: str
    category: str = "unknown"


@dataclass
class LocomoConversation:
    conversation_id: str
    turns: list[LocomoTurn]
    questions: list[LocomoQuestion] = field(default_factory=list)


def load_dataset(
    path: Optional[Path] = None,
    *,
    require_full_size: bool = False,
) -> list[LocomoConversation]:
    """Load LoCoMo conversations.

    Args:
        path: optional explicit path. If None, look at DEFAULT_DATASET_DIR
            and try common filenames (locomo10.json, locomo.json,
            locomo_full.json, train.json).
        require_full_size: if True, raise if conversation count differs
            from 50. Useful for the real benchmark run.
    """
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        for name in ("locomo.json", "locomo10.json", "locomo_full.json", "train.json"):
            candidates.append(DEFAULT_DATASET_DIR / name)

    for cand in candidates:
        if cand.exists():
            return _parse_file(cand, require_full_size=require_full_size)

    raise FileNotFoundError(
        f"LoCoMo dataset not found. Looked at: {[str(c) for c in candidates]}. "
        f"Place the dataset at {DEFAULT_DATASET_DIR}/locomo.json or pass an "
        f"explicit path. Do NOT fabricate a dataset."
    )


def _parse_file(path: Path, *, require_full_size: bool = False) -> list[LocomoConversation]:
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of conversations")

    convs = [_parse_conv(c) for c in raw]
    if require_full_size and len(convs) != 50:
        raise ValueError(
            f"{path}: expected 50 conversations, got {len(convs)}"
        )
    return convs


def _parse_conv(c: dict) -> LocomoConversation:
    turns = [LocomoTurn(role=t["role"], text=t["text"]) for t in c.get("turns", [])]
    questions = [
        LocomoQuestion(
            id=str(q["id"]), text=q["text"], answer=q["answer"],
            category=str(q.get("category", "unknown")),
        )
        for q in c.get("questions", [])
    ]
    return LocomoConversation(
        conversation_id=str(c.get("conversation_id", c.get("id", "?"))),
        turns=turns,
        questions=questions,
    )


def synthetic_mini() -> list[LocomoConversation]:
    """A small in-memory dataset for tests (3 conversations, 5 questions)."""
    return [
        LocomoConversation(
            conversation_id="c1",
            turns=[
                LocomoTurn("user", "Hi, my name is Alice and I work at Acme."),
                LocomoTurn("assistant", "Nice to meet you, Alice."),
                LocomoTurn("user", "I have a cat named Whiskers."),
            ],
            questions=[
                LocomoQuestion("q1", "What is the user's name?", "Alice"),
                LocomoQuestion("q2", "Where does the user work?", "Acme"),
            ],
        ),
        LocomoConversation(
            conversation_id="c2",
            turns=[
                LocomoTurn("user", "I live in Berlin and ride a blue bicycle."),
                LocomoTurn("assistant", "Berlin is a great city."),
            ],
            questions=[
                LocomoQuestion("q3", "What city does the user live in?", "Berlin"),
                LocomoQuestion("q4", "What color is the user's bicycle?", "blue"),
            ],
        ),
        LocomoConversation(
            conversation_id="c3",
            turns=[
                LocomoTurn("user", "My favorite food is sushi."),
            ],
            questions=[
                LocomoQuestion("q5", "What is the user's favorite food?", "sushi"),
            ],
        ),
    ]
