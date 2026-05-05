"""Natural-language curiosity questions — template v1 with optional hooks."""

from __future__ import annotations


def template_question(*, belief_id: str, top_category: str, eig: float) -> str:
    return (
        f"I'm uncertain about belief '{belief_id}'"
        + (f" regarding '{top_category}'" if top_category else "")
        + ". What is the definitive fact?"
    )
