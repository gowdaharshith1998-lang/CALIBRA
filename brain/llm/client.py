"""
SmolLM2 client — minimal chat interface for Calibra integration.

Wraps HuggingFaceTB/SmolLM2-360M-Instruct in a clean message-based API.
Lazy-loads the model on first use so import is cheap.

Used by:
  - brain/llm/gated_generation.py (Phase 3b): belief-gated chat
  - brain/llm/run_hallucination_benchmark.py (Phase 3c): evaluation harness
  - test_llm_client.py: unit tests

Usage:
    client = SmolLM2Client()
    response = client.chat([
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ])
    # response.text == "Paris"
    # response.tokens_in == 42
    # response.tokens_out == 1
    # response.elapsed_s == 0.2
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import time


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


@dataclass
class ChatResponse:
    """Outcome of a single client.chat() call."""
    text: str
    tokens_in: int
    tokens_out: int
    elapsed_s: float

    def __repr__(self) -> str:
        return (
            f"ChatResponse(text={self.text!r}, "
            f"tokens_in={self.tokens_in}, tokens_out={self.tokens_out}, "
            f"elapsed={self.elapsed_s:.2f}s)"
        )


class SmolLM2Client:
    """
    Minimal SmolLM2 chat client.

    Lazy-loads the model on first chat() call. Subsequent calls reuse
    the loaded model.

    Args:
        model_name: HuggingFace model ID (default: SmolLM2-360M-Instruct)
        max_new_tokens: cap on generation length per call (default: 256)
        temperature: 0.0 = greedy (deterministic), >0 = sampling
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._tok = None
        self._model = None

    def _load(self) -> None:
        """Lazy-load model and tokenizer on first use."""
        if self._model is not None:
            return
        # Defer import so module import is cheap
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self._model.eval()

    def chat(
        self,
        messages: list[dict],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ChatResponse:
        """
        Run one chat completion.

        messages: list of {"role": "system"|"user"|"assistant", "content": str}
        Returns ChatResponse with text, token counts, elapsed time.
        """
        self._load()

        max_new = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        temp = temperature if temperature is not None else self.temperature

        inputs = self._tok.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            return_dict=True,
        )

        gen_kwargs = {
            "max_new_tokens": max_new,
            "pad_token_id": self._tok.eos_token_id,
        }
        if temp <= 0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temp

        t0 = time.time()
        out = self._model.generate(**inputs, **gen_kwargs)
        elapsed = time.time() - t0

        prompt_len = inputs["input_ids"].shape[1]
        gen_tokens = out[0][prompt_len:]
        text = self._tok.decode(gen_tokens, skip_special_tokens=True).strip()

        return ChatResponse(
            text=text,
            tokens_in=int(prompt_len),
            tokens_out=int(gen_tokens.shape[0]),
            elapsed_s=elapsed,
        )

    def is_loaded(self) -> bool:
        """True if the model has been loaded into memory."""
        return self._model is not None
