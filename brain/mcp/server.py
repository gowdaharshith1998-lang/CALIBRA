"""Calibra MCP server (FastMCP entry point).

Run via: `python -m brain.mcp.server` (stdio transport, MCP default).
Configured in `.mcp.json` so Claude Code spawns this on demand.

Architecture pattern adapted from:
- the official Anthropic MCP Python SDK (FastMCP) examples
- the local omnix MCP server pattern (Python + sqlite, hybrid stores)
- ruvnet/dynamo-mcp lifecycle reference (pre-shutdown save)

Tools registered:
  observe, observe_text, observe_global, query, recall, status,
  list_beliefs, forget
"""

from __future__ import annotations
import atexit
import json
from typing import Any, Optional

from brain.extraction.regex import RegexExtractor
from brain.mcp.config import default_config
from brain.mcp.persistence import BrainStore
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.tools import CalibraTools


def build_tools() -> CalibraTools:
    """Build a CalibraTools wired to default paths. Used by tests too."""
    config = default_config()
    store = BrainStore(config)
    queue = ExtractionQueue(config.queue_path)
    return CalibraTools(
        store=store, queue=queue,
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
    )


def build_server():
    """Build the FastMCP server. Imported lazily so tests don't pay the cost."""
    from mcp.server.fastmcp import FastMCP

    tools = build_tools()
    app = FastMCP("calibra")

    # Register save-on-shutdown
    atexit.register(tools.store.save_all)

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
    def recall_agent(task_description: str, limit: int = 5) -> str:
        """Find the most relevant Ruflo agents for a task (Phase 6.0c)."""
        return _json(tools.recall_agent(task_description, limit))

    return app, tools


def _json(obj: Any) -> str:
    return json.dumps(obj, default=str)


def main() -> None:
    app, _tools = build_server()
    app.run()


if __name__ == "__main__":
    main()
