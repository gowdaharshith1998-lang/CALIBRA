"""brain.extraction — text → triples → beliefs.

Phase 5.1 ships INFRASTRUCTURE for the extraction layer. Real LLM-driven
extraction is wired in Phase 5.1b once a model is selected and validated.

Public surface:
    Triple, Extractor          — base.py
    MockExtractor              — mock.py
    RegexExtractor             — regex.py
    OpusExtractor, GenericLLMExtractor  — llm_adapters.py (stubs + ClaudeCodeExtractor)
    OllamaExtractor                       — ollama_adapter.py (local Ollama)
    observe_text, ExtractionResult                       — pipeline.py
"""

from brain.extraction.base import Triple, Extractor
from brain.extraction.mock import MockExtractor
from brain.extraction.regex import RegexExtractor
from brain.extraction.llm_adapters import OpusExtractor, GenericLLMExtractor
from brain.extraction.ollama_adapter import OllamaExtractor
from brain.extraction.pipeline import observe_text, ExtractionResult

__all__ = [
    "Triple",
    "Extractor",
    "MockExtractor",
    "RegexExtractor",
    "OpusExtractor",
    "OllamaExtractor",
    "GenericLLMExtractor",
    "observe_text",
    "ExtractionResult",
]
