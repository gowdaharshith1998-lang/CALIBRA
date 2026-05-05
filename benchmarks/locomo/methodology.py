"""Phase 6.5 — equalized LoCoMo methodology (information budget alignment).

Phase 6.4 capped Calibra at 50 drain turns vs full-transcript baseline — an
unfair comparison. 6.5 exposes ``equalized_calibra_prompt`` so the Calibra arm
can see *both* the full conversation transcript and the retrieved belief
context, matching what a fair human study would require.
"""

from __future__ import annotations

from benchmarks.locomo.dataset import LocomoConversation, LocomoQuestion


def format_transcript(conv: LocomoConversation) -> str:
    return "\n".join(f"{t.role}: {t.text}" for t in conv.turns)


def equalized_calibra_prompt(
    conv: LocomoConversation,
    recall_block: str,
    q: LocomoQuestion,
) -> str:
    """Full transcript + recalled beliefs + question (Phase 6.5 fair arm)."""
    transcript = format_transcript(conv)
    rb = recall_block.strip() or "(none)"
    return (
        f"Conversation (full transcript):\n{transcript}\n\n"
        f"Retrieved beliefs (from memory system):\n{rb}\n\n"
        "Answer concisely using the conversation and/or retrieved beliefs. "
        "If the answer is not supported, say you don't know.\n"
        f"Question: {q.text}\nAnswer:"
    )
