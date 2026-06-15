#!/usr/bin/env python3
"""Phase 6.0c bootstrap — ingest .claude/agents/ into Calibra's global brain.

Usage:
    python scripts/bootstrap_agent_library.py [--agents-root PATH]

Idempotent: re-running won't double-count beliefs (observe routes to
existing beliefs by similarity).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sure we can import brain.* when running as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from brain.mcp.agent_library import ingest_agent_library
from brain.mcp.config import default_config
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import make_default_tools


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--agents-root",
        type=Path,
        default=_REPO_ROOT / ".claude" / "agents",
        help="Root directory containing agent .md files",
    )
    args = ap.parse_args()

    if not args.agents_root.exists():
        print(f"agents-root does not exist: {args.agents_root}", file=sys.stderr)
        return 2

    cfg = default_config()
    store = BrainStore(cfg)
    queue = ExtractionQueue(cfg.queue_path)
    tools = make_default_tools(store, queue)

    report = ingest_agent_library(tools, args.agents_root)
    store.save_all()

    print(f"agents parsed:    {report['parsed']}")
    print(f"agents failed:    {report['failed']}")
    print(f"beliefs added:    {report['beliefs_added']}")
    print(f"global brain:     {cfg.global_brain_path}")
    print(f"  -> {len(store.global_brain.network.beliefs)} beliefs total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
