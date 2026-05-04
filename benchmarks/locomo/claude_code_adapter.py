"""ClaudeCodeAdapter — invoke `claude -p` headless, capture stdout.

The adapter is intentionally subprocess-only so it can be mocked cleanly
in tests. Exponential backoff on rate limits / transient failures.
"""

from __future__ import annotations
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Optional, Sequence


DEFAULT_BIN = "claude"
DEFAULT_TIMEOUT_S = 120
DEFAULT_RETRIES = 3
DEFAULT_INITIAL_BACKOFF = 4.0  # seconds


@dataclass
class ClaudeCodeAdapter:
    """Calls Claude Code in non-interactive mode.

    Args:
        bin_path: path to the claude binary (default: just `claude` in PATH)
        timeout_s: per-call timeout
        retries: how many times to retry on non-zero exit
        runner: subprocess.run callable — overridable for testing
    """
    bin_path: str = DEFAULT_BIN
    timeout_s: int = DEFAULT_TIMEOUT_S
    retries: int = DEFAULT_RETRIES
    initial_backoff_s: float = DEFAULT_INITIAL_BACKOFF
    runner: callable = subprocess.run  # type: ignore[assignment]

    def ask(self, prompt: str) -> str:
        """Send `prompt` to Claude Code, return its stdout (the answer)."""
        backoff = self.initial_backoff_s
        last_err: Optional[str] = None
        for attempt in range(self.retries + 1):
            try:
                proc = self.runner(
                    [self.bin_path, "-p", prompt],
                    capture_output=True, text=True,
                    timeout=self.timeout_s, check=False,
                )
                if proc.returncode == 0:
                    return (proc.stdout or "").strip()
                last_err = (proc.stderr or "").strip() or f"exit {proc.returncode}"
            except subprocess.TimeoutExpired:
                last_err = f"timeout after {self.timeout_s}s"
            except FileNotFoundError as e:
                # No retry — bin missing won't fix itself
                raise RuntimeError(f"claude binary not found: {e}") from e
            if attempt < self.retries:
                time.sleep(backoff)
                backoff *= 2
        raise RuntimeError(f"claude -p failed after {self.retries+1} attempts: {last_err}")
