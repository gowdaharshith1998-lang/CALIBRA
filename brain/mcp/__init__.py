"""brain.mcp — Calibra MCP server.

Exposes Calibra (HierarchicalNetwork + extraction pipeline) over the
Model Context Protocol so Claude Code (and any MCP client) can use it
as a memory/calibration layer.

Architecture: HYBRID brain — a global brain at ~/.calibra/global.json plus
a per-project brain at <cwd>/.calibra/project.json. Queries merge results
from both.

Extraction is HYBRID: RegexExtractor synchronously on every observe_text;
LLM extraction queued asynchronously to ~/.calibra/queue.jsonl for later
processing (Phase 6.1 wires the actual LLM caller).
"""

from brain.mcp.config import CalibraConfig, default_config
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore, Scope
from brain.mcp.tools import CalibraTools

__all__ = [
    "CalibraConfig",
    "default_config",
    "BrainStore",
    "Scope",
    "ExtractionQueue",
    "CalibraTools",
]
