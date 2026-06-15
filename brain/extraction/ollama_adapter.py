"""Local Ollama-backed triple extraction (Phi-class models).

Calls ``ollama run <model>`` via subprocess, parses JSON triples from stdout.
Aligns with OpenIE-style LLM triple extraction practice (structured JSON output,
explicit confidence); see Zhao et al. (2025) on schema constraints for LLM
knowledge extraction.

References:
- Zhao et al., "Triple Extraction with Large Language Models: A Survey"
  (arXiv/ACM discourse, 2025) — JSON schema + confidence fields for KG triples.
- Ollama runtime: https://github.com/ollama/ollama (local inference CLI).
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from brain.extraction.base import Extractor, Triple

_EXTRACTION_USER_TEMPLATE = """Extract triples from the following text. Output JSON only:

{{
  "triples": [
    {{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0}}
  ]
}}

Text: {text!r}
Output:"""


def _default_error_log_path() -> Path:
    return Path.home() / ".calibra" / "extraction_errors.log"


class OllamaExtractor(Extractor):
    """Extractor that shells out to ``ollama run`` (local, no cloud API)."""

    def __init__(
        self,
        model: str = "phi4-mini",
        timeout_s: int = 120,
        error_log_path: Path | None = None,
        runner: Callable[..., Any] = subprocess.run,
    ):
        self.model = model
        self.timeout_s = timeout_s
        self.error_log_path = error_log_path or _default_error_log_path()
        self.runner = runner

    def _build_extraction_prompt(self, text: str) -> str:
        return _EXTRACTION_USER_TEMPLATE.format(text=text)

    def _log_error(self, text: str, detail: str) -> None:
        try:
            self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.error_log_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "backend": "ollama",
                            "model": self.model,
                            "text": text[:200],
                            "error": detail[:500],
                        }
                    )
                    + "\n"
                )
        except OSError:
            logging.getLogger(__name__).warning("could not write extraction_errors.log")

    def _parse_triples(self, stdout: str, source_text: str) -> list[Triple]:
        raw = (stdout or "").strip()
        if not raw:
            return []

        # Whole-document JSON first (prompt asks for one JSON object).
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: first {...} block
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end <= start:
                self._log_error(source_text, f"non-json stdout: {raw[:120]!r}")
                return []
            try:
                obj = json.loads(raw[start : end + 1])
            except json.JSONDecodeError as exc:
                self._log_error(source_text, f"json parse: {exc} :: {raw[:120]!r}")
                return []

        items = obj.get("triples") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            self._log_error(source_text, f"missing triples list: {type(obj)}")
            return []

        triples: list[Triple] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if not all(k in item for k in ("subject", "predicate", "object", "confidence")):
                self._log_error(source_text, f"missing keys: {list(item.keys())}")
                continue
            try:
                conf = float(item["confidence"])
            except (TypeError, ValueError):
                self._log_error(source_text, f"bad confidence: {item.get('confidence')!r}")
                continue
            conf = max(0.0, min(1.0, conf))
            try:
                triples.append(
                    Triple(
                        subject=str(item["subject"]),
                        predicate=str(item["predicate"]),
                        object=item["object"],
                        confidence=conf,
                        source_text=source_text[:200],
                    )
                )
            except ValueError as exc:
                self._log_error(source_text, f"triple validation: {exc}")
        return triples

    def extract(self, text: str) -> list[Triple]:
        if not (text or "").strip():
            return []
        prompt = self._build_extraction_prompt(text)
        try:
            result = self.runner(
                ["ollama", "run", self.model, prompt],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            self._log_error(text, f"timeout after {self.timeout_s}s")
            return []
        except FileNotFoundError as exc:
            self._log_error(text, "ollama binary not found on PATH")
            logging.getLogger(__name__).warning("ollama not found: %s", exc)
            return []

        if result.returncode != 0:
            err = (result.stderr or "").strip() or f"exit {result.returncode}"
            self._log_error(text, err)
            return []

        return self._parse_triples(result.stdout or "", text)
