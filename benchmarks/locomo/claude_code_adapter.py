"""ClaudeCodeAdapter — invoke `claude -p` headless, capture stdout.

The adapter is intentionally subprocess-only so it can be mocked cleanly
in tests. Exponential backoff on rate limits / transient failures.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_BIN = "claude"
DEFAULT_TIMEOUT_S = 120
DEFAULT_RETRIES = 5
DEFAULT_INITIAL_BACKOFF = 4.0  # seconds
RATE_LIMIT_INITIAL_BACKOFF = 60.0  # seconds — Max plan throttling
RATE_LIMIT_MAX_BACKOFF = 600.0
_RATE_LIMIT_MARKERS = ("rate limit", "429", "too many requests", "quota")


@dataclass
class ClaudeCodeAdapter:
    """Calls Claude Code in non-interactive mode.

    Args:
        bin_path: path to the claude binary (default: just `claude` in PATH)
        timeout_s: per-call timeout
        retries: how many times to retry on non-zero exit
        runner: subprocess.run callable — overridable for testing
        model_flag: optional ``claude -p --model`` for scoring / judge arm
    """

    bin_path: str = DEFAULT_BIN
    timeout_s: int = DEFAULT_TIMEOUT_S
    retries: int = DEFAULT_RETRIES
    initial_backoff_s: float = DEFAULT_INITIAL_BACKOFF
    runner: callable = subprocess.run  # type: ignore[assignment]
    model_flag: str | None = None

    def _argv(self, prompt: str) -> Sequence[str]:
        cmd: list[str] = [self.bin_path, "-p"]
        if self.model_flag:
            cmd += ["--model", self.model_flag]
        cmd.append(prompt)
        return cmd

    @staticmethod
    def _is_rate_limited(err: str) -> bool:
        low = err.lower()
        return any(m in low for m in _RATE_LIMIT_MARKERS)

    def ask(self, prompt: str) -> str:
        """Send `prompt` to Claude Code, return its stdout (the answer)."""
        backoff = self.initial_backoff_s
        last_err: str | None = None
        for attempt in range(self.retries + 1):
            try:
                proc = self.runner(
                    list(self._argv(prompt)),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                if proc.returncode == 0:
                    return (proc.stdout or "").strip()
                last_err = (proc.stderr or "").strip() or f"exit {proc.returncode}"
            except subprocess.TimeoutExpired:
                last_err = f"timeout after {self.timeout_s}s"
            except FileNotFoundError as e:
                raise RuntimeError(f"claude binary not found: {e}") from e
            if attempt < self.retries:
                if self._is_rate_limited(last_err or ""):
                    if self.initial_backoff_s <= 0:
                        sleep_s = 0.0
                    else:
                        sleep_s = min(self.initial_backoff_s * (2**attempt), RATE_LIMIT_MAX_BACKOFF)
                else:
                    sleep_s = backoff
                    backoff *= 2
                time.sleep(sleep_s)
        raise RuntimeError(f"claude -p failed after {self.retries + 1} attempts: {last_err}")

    async def ask_async(
        self,
        prompt: str,
        semaphore: asyncio.Semaphore,
    ) -> str:
        """Async `claude -p` using asyncio.create_subprocess_exec."""
        async with semaphore:
            backoff = self.initial_backoff_s
            last_err: str | None = None
            for attempt in range(self.retries + 1):
                try:
                    argv = list(self._argv(prompt))
                    proc = await asyncio.create_subprocess_exec(
                        *argv,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    try:
                        stdout, stderr = await asyncio.wait_for(
                            proc.communicate(), timeout=self.timeout_s
                        )
                    except TimeoutError:
                        proc.kill()
                        await proc.communicate()
                        last_err = f"timeout after {self.timeout_s}s"
                        if attempt < self.retries:
                            await asyncio.sleep(backoff)
                            backoff = min(backoff * 2, 60.0)
                        continue
                    if proc.returncode == 0:
                        return stdout.decode().strip()
                    last_err = stderr.decode().strip() or f"exit {proc.returncode}"
                except FileNotFoundError as e:
                    raise RuntimeError(f"claude binary not found: {e}") from e
                if attempt < self.retries:
                    if self._is_rate_limited(last_err or ""):
                        if self.initial_backoff_s <= 0:
                            sleep_s = 0.0
                        else:
                            sleep_s = min(
                                self.initial_backoff_s * (2**attempt), RATE_LIMIT_MAX_BACKOFF
                            )
                    else:
                        sleep_s = backoff
                        backoff = min(backoff * 2, 60.0)
                    await asyncio.sleep(sleep_s)
            raise RuntimeError(
                f"claude -p async failed after {self.retries + 1} attempts: {last_err}"
            )
