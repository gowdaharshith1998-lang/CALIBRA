"""CalibraAdapter — wraps Calibra's MCP tools for the LoCoMo runner.

The runner doesn't talk to a real MCP transport during the benchmark —
it imports CalibraTools directly. This is faster and avoids the stdio
roundtrip per turn. The MCP server is still the production deployment.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.persistence import BrainStore, Scope
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.tools import CalibraTools


@dataclass
class CalibraAdapter:
    """Per-conversation Calibra wrapper. reset() yields a fresh project brain
    at a unique tmpdir, leaving the global brain shared across conversations.
    """
    cfg: CalibraConfig
    tools: CalibraTools

    @classmethod
    def fresh(cls, tmp_dir: Path) -> "CalibraAdapter":
        cfg = CalibraConfig(
            global_dir=tmp_dir / "global",
            project_dir=tmp_dir / "proj",
            autosave_observations=999, autosave_seconds=999.0,
            load_error_log=tmp_dir / "errs.log",
        )
        store = BrainStore(cfg)
        queue = ExtractionQueue(cfg.queue_path)
        tools = CalibraTools(
            store=store, queue=queue, regex_extractor=RegexExtractor(),
        )
        return cls(cfg=cfg, tools=tools)

    def observe_turn(self, text: str) -> None:
        if not text.strip():
            return
        self.tools.observe_text(text, scope="project")

    def recall_context(self, query: str, limit: int = 5) -> str:
        """Return a short text block of recalled beliefs, suitable for
        inclusion as context in a prompt. Empty string if no beliefs."""
        out = self.tools.recall(query, limit=limit, include_global=True)
        lines = []
        for r in out["results"]:
            summary = r.get("summary", {})
            if summary.get("type") == "Belief":
                value = summary.get("mu")
            elif summary.get("type") == "Categorical":
                value = summary.get("top")
            else:
                value = "?"
            lines.append(f"- {r['belief']} = {value} (confidence={r['confidence']:.2f})")
        return "\n".join(lines)
