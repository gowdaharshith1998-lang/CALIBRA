"""ExtractionQueue — append-only JSONL queue for async LLM extraction.

The queue is intentionally simple: every observe_text() call appends one
line to ~/.calibra/queue.jsonl. A separate drainer reads pending lines,
runs an LLM extractor on each, and applies any new triples back to the
brain. Phase 6.0 ships the queue + drainer infra; Phase 6.1 wires a real
LLM caller. The default extractor is a no-op stub so the server can run
without an LLM available.
"""

from __future__ import annotations
import json
import time
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional

from brain.extraction.base import Extractor, Triple


@dataclass
class QueueItem:
    """One line in the extraction queue."""
    text: str
    scope: str            # "global" | "project"
    enqueued_at: float
    project_dir: str       # which project this came from


class ExtractionQueue:
    """Append-only JSONL queue with a non-destructive drain.

    Drainer reads from the start of the file, processes each item,
    and tracks how many have been processed. After a drain, processed
    items are pruned by rewriting the file with only the unprocessed
    tail. This avoids unbounded growth without complicating the writer.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def enqueue(self, text: str, scope: str, project_dir: str) -> None:
        item = QueueItem(
            text=text, scope=scope,
            enqueued_at=time.time(), project_dir=project_dir,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(asdict(item)) + "\n")

    def depth(self) -> int:
        if not self.path.exists():
            return 0
        with self._lock:
            with open(self.path) as f:
                return sum(1 for _ in f)

    def _read_items(self) -> list[QueueItem]:
        if not self.path.exists():
            return []
        items: list[QueueItem] = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(QueueItem(**json.loads(line)))
                except (ValueError, TypeError):
                    continue
        return items

    def drain(
        self,
        handler: Callable[[QueueItem], list[Triple]],
        max_items: Optional[int] = None,
    ) -> int:
        """Process up to max_items pending items. Returns count processed.

        handler may raise; on exception, the item is left in the queue.
        Successfully processed items are removed by rewriting the file
        with the unprocessed tail.
        """
        with self._lock:
            items = self._read_items()
            if not items:
                return 0
            limit = len(items) if max_items is None else min(max_items, len(items))
            processed = 0
            failed_indexes: list[int] = []
            for i in range(limit):
                try:
                    handler(items[i])
                    processed += 1
                except Exception:
                    failed_indexes.append(i)
            # Tail = (failed items in 0..limit) + (items at limit..end)
            tail = [items[i] for i in failed_indexes] + items[limit:]
            with open(self.path, "w") as f:
                for it in tail:
                    f.write(json.dumps(asdict(it)) + "\n")
            return processed

    def clear(self) -> None:
        with self._lock:
            if self.path.exists():
                self.path.unlink()
