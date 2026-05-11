"""Bridge session between local runtime and external AI prompting."""

from __future__ import annotations

from brain.connectors import LocalCalibraSession
from brain.ingestion import ingest_conversation
from brain.storage import MemoryPolicy

from .prompt_injector import inject_context


class AIContextBridge:
    def __init__(self, session: LocalCalibraSession) -> None:
        self.session = session

    def compile_for_ai(self, prompt: str, *, style: str = "compact") -> str:
        packet = self.session.search_memory(prompt)
        return inject_context(prompt, packet, style=style)

    def remember_ai_exchange(
        self,
        user_prompt: str,
        ai_answer: str,
        *,
        policy: MemoryPolicy | None = None,
    ):
        messages = [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": ai_answer},
        ]
        return ingest_conversation(
            messages,
            self.session.runtime.graph,
            policy=policy,
        )
