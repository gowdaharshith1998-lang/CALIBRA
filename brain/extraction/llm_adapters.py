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
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from brain.extraction.base import Extractor, ExtractionError, Triple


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


# ============================================================
# ClaudeCodeExtractor — Phase 5.1b. Wraps `claude -p` headless mode.
# ============================================================


_CLAUDE_CODE_PROMPT_TEMPLATE = """You are a knowledge-extraction service. Extract factual triples from the input text. A triple is (subject, predicate, object) describing one fact.

Rules:
- Output one JSON object per line, no other text, no markdown fences.
- Each line has shape: {{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0-1.0}}
- Subject and object are short noun phrases (1-5 words).
- Predicate is a snake_case relation: is_a, name, located_in, works_at, likes, dislikes, etc.
- confidence is your self-assessed certainty (0.0 = unsure, 1.0 = explicitly stated).
- If no triples can be extracted, output an empty response (no lines).
- Never wrap output in code fences. Never add commentary.

Input text:
{text}
"""


def _default_error_log_path() -> Path:
    return Path.home() / ".calibra" / "extraction_errors.log"


class ClaudeCodeExtractor(Extractor):
    """LLM extractor backed by `claude -p` headless mode.

    Reuses the Phase 6.1 subprocess pattern from
    benchmarks/locomo/claude_code_adapter.py. Works under any plan that
    has `claude` on PATH (Max plan, Pro plan, API plan with claude CLI).

    Slower than direct API (~5-15s per call) — must be drained async.
    """

    def __init__(
        self,
        claude_binary: str = "claude",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        model_flag: Optional[str] = None,
        error_log_path: Optional[Path] = None,
        runner: Callable = subprocess.run,
    ):
        self.claude_binary = claude_binary
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.model_flag = model_flag
        self.error_log_path = error_log_path or _default_error_log_path()
        self.runner = runner

    # ------------------------------------------------------------------
    def _build_prompt(self, text: str) -> str:
        return _CLAUDE_CODE_PROMPT_TEMPLATE.format(text=text)

    def _argv(self) -> list[str]:
        argv = [self.claude_binary, "-p"]
        if self.model_flag:
            argv += ["--model", self.model_flag]
        return argv

    def _log_error(self, text: str, detail: str) -> None:
        try:
            self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.error_log_path, "a") as f:
                f.write(json.dumps({
                    "ts": time.time(),
                    "text": text[:200],
                    "error": detail[:500],
                }) + "\n")
        except OSError:
            logging.getLogger(__name__).warning("could not write extraction_errors.log")

    def _parse_output(self, stdout: str, source_text: str) -> list[Triple]:
        triples: list[Triple] = []
        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if not (line.startswith("{") and line.endswith("}")):
                self._log_error(source_text, f"non-json line: {line[:120]}")
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                self._log_error(source_text, f"json parse: {e} :: {line[:120]}")
                continue
            if not all(k in obj for k in ("subject", "predicate", "object", "confidence")):
                self._log_error(source_text, f"missing keys: {list(obj.keys())}")
                continue
            try:
                conf = float(obj["confidence"])
            except (TypeError, ValueError):
                self._log_error(source_text, f"bad confidence: {obj.get('confidence')!r}")
                continue
            conf = max(0.0, min(1.0, conf))
            try:
                triples.append(Triple(
                    subject=str(obj["subject"]),
                    predicate=str(obj["predicate"]),
                    object=obj["object"],
                    confidence=conf,
                    source_text=source_text[:200],
                ))
            except ValueError as e:
                self._log_error(source_text, f"triple validation: {e}")
        return triples

    def extract(self, text: str) -> list[Triple]:
        prompt = self._build_prompt(text)
        last_error: str = ""
        for attempt in range(self.max_retries + 1):
            try:
                result = self.runner(
                    self._argv(),
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                last_error = f"timeout after {self.timeout_seconds}s"
                self._log_error(text, last_error)
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                return []
            except FileNotFoundError as e:
                # `claude` not on PATH — permanent failure, do not retry.
                raise ExtractionError(
                    f"claude binary not found: {self.claude_binary}"
                ) from e

            if result.returncode != 0:
                last_error = (result.stderr or "").strip() or f"exit {result.returncode}"
                self._log_error(text, last_error)
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                return []

            return self._parse_output(result.stdout or "", text)

        return []
