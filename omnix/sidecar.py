"""OMNIX sidecar — recall_and_augment.

Phase 7.0 MVP. Builds CalibraTools wired to the working_dir's project brain
plus the global brain (~/.calibra by default, or CALIBRA_GLOBAL_DIR override),
runs `tools.recall(prompt, ...)`, filters by confidence_floor, and prepends
an injection block of "Known facts" to the user's prompt.

Architectural decisions (per spec):
- Prepend to user message (not a system message) for the MVP.
- Zero beliefs after filtering => return original prompt unchanged, no block.
- MCP exposure of the sidecar is out of scope for 7.0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools


@dataclass
class AugmentedPrompt:
    """Result of recall_and_augment."""

    original_prompt: str
    recalled_beliefs: list[dict] = field(default_factory=list)
    augmented_prompt: str = ""
    n_beliefs_injected: int = 0


def _config_for(working_dir: Path) -> CalibraConfig:
    """Build a CalibraConfig pinned to the supplied working_dir.

    Honours CALIBRA_GLOBAL_DIR for the global brain so callers (and tests)
    can isolate from ~/.calibra.
    """
    global_dir = Path(
        os.environ.get("CALIBRA_GLOBAL_DIR", Path.home() / ".calibra")
    )
    project_dir = Path(working_dir) / ".calibra"
    return CalibraConfig(
        global_dir=global_dir,
        project_dir=project_dir,
        load_error_log=global_dir / "load_errors.log",
    )


def _build_tools(working_dir: Path) -> CalibraTools:
    cfg = _config_for(working_dir)
    store = BrainStore(cfg)
    queue = ExtractionQueue(cfg.queue_path)
    return CalibraTools(
        store=store, queue=queue, regex_extractor=RegexExtractor()
    )


def _format_injection_block(beliefs: list[dict], original_prompt: str) -> str:
    """Produce the canonical 'Known facts' block prepended to the prompt."""
    lines = ["Known facts (from Calibra memory layer):"]
    for b in beliefs:
        name = b.get("belief", "?")
        summary = _summary_text(b.get("summary", {}))
        c = float(b.get("confidence", 0.0))
        r = float(b.get("reliability", 1.0))
        lines.append(f"- {name}: {summary} (confidence: {c:.2f}, reliability: {r:.2f})")
    lines.append("")
    lines.append("User prompt:")
    lines.append(original_prompt)
    return "\n".join(lines)


def _summary_text(summary: dict) -> str:
    """Render a belief summary dict to a short human-readable string."""
    if not isinstance(summary, dict):
        return str(summary)
    t = summary.get("type")
    if t == "Belief":
        mu = summary.get("mu")
        return f"mu={mu:.3f}" if isinstance(mu, (int, float)) else str(summary)
    if t == "Categorical":
        top = summary.get("top")
        if top is not None:
            return f"top={top}"
        return "categorical"
    return str(summary)


def recall_and_augment(
    prompt: str,
    working_dir: Path,
    max_beliefs: int = 10,
    confidence_floor: float = 0.3,
    tools: Optional[CalibraTools] = None,
) -> AugmentedPrompt:
    """Recall top-K beliefs for `prompt`, filter, and prepend injection block.

    Args:
        prompt: the user's prompt.
        working_dir: project root — its `.calibra/` is read as the project brain.
        max_beliefs: cap on beliefs after filtering.
        confidence_floor: drop beliefs whose confidence is below this.
        tools: optional pre-built CalibraTools (mainly for tests).

    Returns:
        AugmentedPrompt. If no beliefs survive filtering, augmented_prompt
        equals original_prompt and n_beliefs_injected == 0.
    """
    t = tools if tools is not None else _build_tools(Path(working_dir))
    raw = t.recall(topic=prompt, limit=max_beliefs, include_global=True)
    results = list(raw.get("results", []))

    filtered = [
        b for b in results if float(b.get("confidence", 0.0)) >= confidence_floor
    ][:max_beliefs]

    if not filtered:
        return AugmentedPrompt(
            original_prompt=prompt,
            recalled_beliefs=[],
            augmented_prompt=prompt,
            n_beliefs_injected=0,
        )

    block = _format_injection_block(filtered, prompt)
    return AugmentedPrompt(
        original_prompt=prompt,
        recalled_beliefs=filtered,
        augmented_prompt=block,
        n_beliefs_injected=len(filtered),
    )
