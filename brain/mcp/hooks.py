"""Post-turn ingestion hook handler.

Claude Code's post-turn hooks (or any agent's "I just took a turn"
trigger) call into here with the user's last message and/or the
assistant's response. The handler runs RegexExtractor synchronously
and queues the same text for async LLM extraction.

This mirrors what observe_text does, but with structured logging so
the hook contract is clear.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from brain.mcp.tools import CalibraTools


@dataclass
class HookResult:
    accepted_count: int
    queue_depth: int
    error: Optional[str] = None


def post_turn(
    tools: CalibraTools,
    user_text: Optional[str] = None,
    assistant_text: Optional[str] = None,
    scope: str = "project",
) -> HookResult:
    """Ingest one turn. Returns a small struct for logging.

    For now we only ingest the user's text (the assistant's output is
    likely to be assertions about the user, but extracting from it is
    higher-risk for hallucinated triples). Phase 6.0b can revisit.
    """
    text = (user_text or "").strip()
    if not text:
        return HookResult(accepted_count=0, queue_depth=tools.queue.depth())
    try:
        out = tools.observe_text(text, scope=scope)
    except Exception as e:
        return HookResult(accepted_count=0, queue_depth=tools.queue.depth(), error=str(e))
    return HookResult(
        accepted_count=len(out.get("regex_triples", [])),
        queue_depth=int(out.get("queue_depth", 0)),
    )
