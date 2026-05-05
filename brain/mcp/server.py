"""Calibra MCP server (FastMCP entry point).

Run via: `python -m brain.mcp.server` (stdio transport, MCP default).
Configured in `.mcp.json` so Claude Code spawns this on demand.

Architecture pattern adapted from:
- the official Anthropic MCP Python SDK (FastMCP) examples
- the local omnix MCP server pattern (Python + sqlite, hybrid stores)
- ruvnet/dynamo-mcp lifecycle reference (pre-shutdown save)

Tools registered include observe, observe_text, observe_global, query, recall,
status, list_beliefs, consolidate, forget, feedback, recall_agent, drain_queue,
working memory / episodic / sleep / associative / curiosity MCP tools as wired.
"""

from __future__ import annotations
import atexit
import json
import os
from typing import Any, Optional

from brain.extraction.base import Extractor
from brain.extraction.llm_adapters import ClaudeCodeExtractor
from brain.extraction.regex import RegexExtractor
from brain.mcp.config import default_config, max_drain_concurrency
from brain.mcp.persistence import BrainStore
from brain.mcp.extraction_queue import BackgroundDrainer, ExtractionQueue
from brain.mcp.tools import CalibraTools, make_default_tools


def _build_llm_extractor() -> Optional[Extractor]:
    """Phase 5.1b: pick the LLM extractor based on CALIBRA_EXTRACTOR.

    - "claude_code" (default) → ClaudeCodeExtractor (subprocess `claude -p`)
    - "noop" → None (queue accumulates, drainer never starts)
    - "mock" → None (tests inject their own)

    Slowest but free under Max plan. Future phases can add "anthropic_api"
    once API spend is enabled.
    """
    name = os.environ.get("CALIBRA_EXTRACTOR", "claude_code").lower()
    if name == "claude_code":
        return ClaudeCodeExtractor()
    return None


def build_tools() -> CalibraTools:
    """Build a CalibraTools wired to default paths. Used by tests too."""
    config = default_config()
    store = BrainStore(config)
    queue = ExtractionQueue(config.queue_path)
    return make_default_tools(store, queue)


def build_server():
    """Build the FastMCP server. Imported lazily so tests don't pay the cost."""
    from mcp.server.fastmcp import FastMCP

    tools = build_tools()
    app = FastMCP("calibra")

    # Register save-on-shutdown
    atexit.register(tools.store.save_all)

    # Phase 5.1b: wire the real LLM extractor + start background drainer.
    # Tests can disable with CALIBRA_DRAIN_DISABLED=1.
    drainer: Optional[BackgroundDrainer] = None
    if os.environ.get("CALIBRA_DRAIN_DISABLED") != "1":
        extractor = _build_llm_extractor()
        if extractor is not None:
            tools.llm_extractor = extractor
            poll = float(os.environ.get("CALIBRA_DRAIN_INTERVAL_SECONDS", "30"))
            max_conc = max_drain_concurrency(default=1)
            consol_h = float(os.environ.get("CALIBRA_CONSOLIDATE_INTERVAL_HOURS", "24"))
            compact_h = float(os.environ.get("CALIBRA_COMPACT_INTERVAL_HOURS", "6"))
            retain_d = float(os.environ.get("CALIBRA_COMPACT_RETAIN_DAYS", "7"))
            drainer = BackgroundDrainer(
                queue=tools.queue,
                tools=tools,
                extractor=extractor,
                poll_interval=poll,
                max_concurrent=max_conc,
                consolidate_interval_hours=consol_h,
                compact_interval_hours=compact_h,
                compact_retain_days=retain_d,
            )
            tools.drainer = drainer
            drainer.start()
            atexit.register(drainer.stop)

    # ─── tool registrations ───────────────────────────────────────────
    @app.tool()
    def observe(hint: str, value: Any, scope: str = "project") -> str:
        """Direct programmatic observation. scope = 'global' | 'project'."""
        return _json(tools.observe(hint, value, scope))

    @app.tool()
    def observe_text(text: str, scope: str = "project") -> str:
        """Ingest free-form text (regex sync, LLM async). scope = 'global' | 'project'."""
        return _json(tools.observe_text(text, scope))

    @app.tool()
    def observe_global(hint: str, value: Any) -> str:
        """Direct observation routed to the GLOBAL brain."""
        return _json(tools.observe_global(hint, value))

    @app.tool()
    def query(belief_name: str, value: Optional[Any] = None) -> str:
        """Calibrated query — returns CalibrationResult-shaped dict."""
        return _json(tools.query(belief_name, value))

    @app.tool()
    def recall(topic: str, limit: int = 5, include_global: bool = True) -> str:
        """Top-K relevant beliefs across project + (optionally) global brain."""
        return _json(tools.recall(topic, limit, include_global))

    @app.tool()
    def status() -> str:
        """Brain stats: belief counts, mean confidence, queue depth."""
        return _json(tools.status())

    @app.tool()
    def list_beliefs(scope: str = "project", limit: int = 50, min_confidence: float = 0.0) -> str:
        """Inspection: list beliefs in a scope, ranked by confidence."""
        return _json(tools.list_beliefs(scope, limit, min_confidence))

    @app.tool()
    def forget(belief_name: str, scope: str = "project") -> str:
        """Explicit deletion of a belief from a scope."""
        return _json(tools.forget(belief_name, scope))

    @app.tool()
    def consolidate(
        scope: str = "project",
        similarity_threshold: float = 0.92,
        dry_run: bool = False,
    ) -> str:
        """Phase 5.7: union-find consolidate near-duplicate beliefs in a scope."""
        return _json(tools.consolidate(scope, similarity_threshold, dry_run))

    @app.tool()
    def feedback(
        belief_name: str,
        kind: str,
        scope: str = "project",
        weight: float = 1.0,
    ) -> str:
        """Phase 5.5: record explicit user feedback (confirm | contradict)."""
        return _json(tools.feedback(belief_name, kind, scope, weight))

    @app.tool()
    def recall_agent(task_description: str, limit: int = 5) -> str:
        """Find the most relevant Ruflo agents for a task (Phase 6.0c)."""
        return _json(tools.recall_agent(task_description, limit))

    @app.tool()
    def drain_queue(max_items: Optional[int] = None) -> str:
        """Synchronously drain pending queue items (Phase 5.1b on-demand)."""
        n = tools.drain_queue(max_items=max_items)
        return _json({"ok": True, "drained": int(n)})

    # --- Working memory tools (Phase 5.11) ---

    @app.tool()
    def working_memory_add(content: str, related_beliefs: str = "") -> str:
        """Phase 5.11: add a short-term working-memory item."""
        ids = [x.strip() for x in related_beliefs.split(",") if x.strip()]
        return _json(tools.working_memory_add(content, ids or None))

    @app.tool()
    def working_memory_list(threshold: float = 0.1) -> str:
        """Phase 5.11: list active working-memory items."""
        return _json(tools.working_memory_list(threshold=threshold))

    @app.tool()
    def working_memory_consolidate(item_id: str) -> str:
        """Phase 5.11: promote a WM item into long-term beliefs."""
        return _json(tools.working_memory_consolidate(item_id))

    # --- Episodic tools (Phase 5.12) ---
    # BackgroundDrainer runs episode consolidation every CALIBRA_EPISODE_INTERVAL_MIN.

    @app.tool()
    def episodes_list(since: float = 0.0, limit: int = 50, scope: str = "project") -> str:
        """Phase 5.12: list episodic memories since unix time."""
        return _json(tools.episodes_list(since=since, limit=limit, scope=scope))

    @app.tool()
    def episodes_recall(query: str, scope: str = "project", limit: int = 20) -> str:
        """Phase 5.12: substring recall over episode summaries."""
        return _json(tools.episodes_recall(query=query, scope=scope, limit=limit))

    # --- Sleep / replay (Phase 5.13) ---

    @app.tool()
    def sleep_status() -> str:
        """Phase 5.13: idle/sleep heartbeat and last replay stats."""
        return _json(tools.sleep_status())

    @app.tool()
    def sleep_force_replay(scope: str = "project") -> str:
        """Phase 5.13: bypass idle gate and rehearse episodic traces."""
        return _json(tools.sleep_force_replay(scope=scope))

    # --- Associative Hopfield recall (Phase 5.14) ---

    @app.tool()
    def recall_associative(query: str, beta: float = 8.0, scope: str = "project") -> str:
        """Pattern-completion recall — modern continuous Hopfield dynamics."""
        return _json(tools.recall_associative(query=query, beta=beta, scope=scope))

    # --- Curiosity (Phase 5.15) ---

    @app.tool()
    def curiosity_top_k(k: int = 10) -> str:
        """Highest-EIG unanswered curiosity questions."""
        return _json(tools.curiosity_top_k(k=k))

    @app.tool()
    def curiosity_answer(question_id: str, answer: str) -> str:
        """Record an answer and ingest as an observation."""
        return _json(tools.curiosity_answer(question_id=question_id, answer=answer))

    return app, tools


def _json(obj: Any) -> str:
    return json.dumps(obj, default=str)


def main() -> None:
    app, _tools = build_server()
    app.run()


if __name__ == "__main__":
    main()
