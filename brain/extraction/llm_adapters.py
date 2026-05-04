"""LLM-driven extractor stubs — Phase 5.1 scaffolds; wired in 5.1b.

Three adapters are scaffolded: OpusExtractor (Anthropic API),
OllamaExtractor (local Ollama), and GenericLLMExtractor (any callable).
All three raise NotImplementedError on extract() — wiring them requires:

  1. Choosing a model (Phi-4? Llama-3.3? Opus 4.7?).
  2. Validating extraction reliability on real text.
  3. Adding governance (Phase 5.2): prompt-injection defenses, hallucinated-
     triple detection, output schema enforcement.

Prompt templates below are READY TO USE — they're written following the
2025-2026 consensus on LLM triple extraction:

  - Show 3-5 in-context examples (few-shot still beats zero-shot for
    schema adherence, per Zhao et al. 2025).
  - Force JSON output with an explicit schema.
  - Ask for self-reported confidence per triple (used by
    Extractor.extract_with_threshold).
  - Include a "no-extraction" escape hatch so the model doesn't hallucinate
    triples from triple-free input.
"""

from __future__ import annotations
from typing import Callable

from brain.extraction.base import Extractor, Triple


# ============================================================
# Prompt templates — ready for 5.1b to consume.
# ============================================================

EXTRACTION_SYSTEM_PROMPT = """You are a precise knowledge-extraction tool. \
Your job is to extract atomic (subject, predicate, object) triples from text.

Rules:
1. Only extract facts that are EXPLICITLY stated. Do not infer.
2. If the user says "I", the subject is "user".
3. Predicates should be snake_case verbs or relations: is_a, likes, works_at, lives_in, etc.
4. Objects can be strings, numbers, or category labels.
5. For each triple, report confidence in [0, 1] reflecting how certain the source text was.
6. If no facts are extractable, return an empty list.
7. NEVER hallucinate. Empty output is correct output for triple-free text.
"""


EXTRACTION_USER_TEMPLATE = """Extract triples from the following text. Output JSON only:

{{
  "triples": [
    {{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0}}
  ]
}}

Examples:

Text: "I am a software engineer."
Output: {{"triples": [{{"subject": "user", "predicate": "is_a", "object": "software engineer", "confidence": 0.95}}]}}

Text: "Paris is the capital of France."
Output: {{"triples": [{{"subject": "Paris", "predicate": "capital_of", "object": "France", "confidence": 0.98}}]}}

Text: "Maybe she likes jazz, I'm not sure."
Output: {{"triples": [{{"subject": "she", "predicate": "likes", "object": "jazz", "confidence": 0.4}}]}}

Text: "It's a nice day."
Output: {{"triples": []}}

Text: {text!r}
Output:"""


def _stub_message(extractor_name: str) -> str:
    return (
        f"{extractor_name} is scaffolded but not wired. "
        f"Prompt templates and adapter shape are ready in "
        f"brain/extraction/llm_adapters.py — wire in Phase 5.1b after "
        f"selecting a model and validating extraction reliability."
    )


class OpusExtractor(Extractor):
    """Calls Anthropic's Claude API. Requires ANTHROPIC_API_KEY env var.

    Phase 5.1: scaffolded only. Phase 5.1b will wire the actual API call
    using the prompt templates in this module.
    """

    def __init__(self, model: str = "claude-opus-4-7", api_key: str | None = None):
        self.model = model
        self.api_key = api_key

    def extract(self, text: str) -> list[Triple]:
        raise NotImplementedError(_stub_message("OpusExtractor"))


class OllamaExtractor(Extractor):
    """Calls a local Ollama instance. Requires Ollama running.

    Phase 5.1: scaffolded only. Phase 5.1b will wire the actual HTTP call.
    """

    def __init__(self, model: str = "phi-4", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def extract(self, text: str) -> list[Triple]:
        raise NotImplementedError(_stub_message("OllamaExtractor"))


class GenericLLMExtractor(Extractor):
    """Generic adapter taking a callable that maps prompt → completion.

    Phase 5.1: scaffolded only. Phase 5.1b will wire prompt construction
    and JSON parsing.

    Example future usage (NOT YET WORKING):
        ext = GenericLLMExtractor(lambda p: my_llm_call(p))
        ext.extract("I am a chef.")
    """

    def __init__(self, llm_fn: Callable[[str], str]):
        self.llm_fn = llm_fn

    def extract(self, text: str) -> list[Triple]:
        raise NotImplementedError(_stub_message("GenericLLMExtractor"))
