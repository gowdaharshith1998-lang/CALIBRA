"""CalibraAdapter — wraps Calibra's MCP tools for the LoCoMo runner.

The runner doesn't talk to a real MCP transport during the benchmark —
it imports CalibraTools directly. This is faster and avoids the stdio
roundtrip per turn. The MCP server is still the production deployment.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig, max_drain_concurrency
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools


@dataclass
class CalibraAdapter:
    """Per-conversation Calibra wrapper. reset() yields a fresh project brain
    at a unique tmpdir, leaving the global brain shared across conversations.
    """

    cfg: CalibraConfig
    tools: CalibraTools
    _drainer: Any | None = field(default=None, repr=False)
    _n_extractions: int = field(default=0, repr=False)

    @classmethod
    def fresh(
        cls,
        tmp_dir: Path,
        *,
        llm_extractor=None,
    ) -> CalibraAdapter:
        cfg = CalibraConfig(
            global_dir=tmp_dir / "global",
            project_dir=tmp_dir / "proj",
            autosave_observations=999,
            autosave_seconds=999.0,
            load_error_log=tmp_dir / "errs.log",
        )
        store = BrainStore(cfg)
        queue = ExtractionQueue(cfg.queue_path)
        tools = CalibraTools(
            store=store,
            queue=queue,
            regex_extractor=RegexExtractor(),
            llm_extractor=llm_extractor,
        )
        drainer = None
        drain_disabled = os.environ.get("CALIBRA_DRAIN_DISABLED") == "1"
        if llm_extractor is not None and not drain_disabled:
            from brain.mcp.extraction_queue import BackgroundDrainer

            drainer = BackgroundDrainer(
                queue,
                tools,
                llm_extractor,
                poll_interval=999.0,  # don't auto-poll; we call drain_now() explicitly
                max_concurrent=max_drain_concurrency(default=5),
                governance_enabled=True,
                consolidate_interval_hours=0,  # disable during benchmark
                compact_interval_hours=0,
            )
            tools.drainer = drainer
        return cls(cfg=cfg, tools=tools, _drainer=drainer)

    def observe_turn(self, text: str) -> None:
        if not text.strip():
            return
        self.tools.observe_text(text, scope="project")

    def drain_and_wait(
        self,
        max_wait_s: float = 1200.0,
        max_items: int | None = None,
    ) -> int:
        """Drain the extraction queue synchronously. Returns n items processed.

        Args:
            max_wait_s: hard wall-clock limit on drain time.
            max_items:  limit total items extracted across all drain_now() calls.
                        None = no limit (drain everything). When set, captures
                        the N most important (earliest) items and leaves the
                        rest unprocessed. Useful for time-boxing extraction.
        """
        if self._drainer is None:
            return 0
        deadline = time.time() + max_wait_s
        n_processed = 0
        batch_size = 10
        while time.time() < deadline:
            depth = self.tools.queue.depth()
            if depth == 0:
                break
            remaining_budget = (max_items - n_processed) if max_items is not None else batch_size
            if remaining_budget <= 0:
                break
            n = self._drainer.drain_now(max_items=min(batch_size, remaining_budget))
            n_processed += n
            if n == 0:
                break
            if self.tools.queue.depth() == 0:
                break
            time.sleep(0.5)
        self._n_extractions = n_processed
        return n_processed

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

    def brain_stats(self) -> dict:
        """Return brain state metrics for the report."""
        s = self.tools.status()
        return {
            "n_beliefs": s.get("n_beliefs_project", 0) + s.get("n_beliefs_global", 0),
            "mean_confidence": s.get("mean_confidence", 0.0),
            "n_extractions": self._n_extractions,
        }
