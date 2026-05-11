"""SmolLM2 organ implementation."""

from __future__ import annotations

from .hf_text_organ import HuggingFaceTextOrgan


class SmolLM2Organ(HuggingFaceTextOrgan):
    """SmolLM2-specific local neural organ configuration."""

    def __init__(self) -> None:
        super().__init__(
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            name="smollm2",
            capabilities={"generate", "chat", "extract", "summarize", "route"},
            trust_remote_code=False,
        )
