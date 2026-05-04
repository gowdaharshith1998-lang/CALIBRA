# Phase 5.1b — `claude -p` as the LLM extractor backend

**Status:** ready to execute  
**Branch:** active-inference  
**Baseline:** 501 tests passing, commit `304bbbf` on origin  
**Target:** 513 tests passing (≈12 new tests), zero regressions  
**Estimated effort:** 2-3 hours of focused execution by an autonomous Claude Code agent  
**Co-author trailer rule:** NEVER add. CLAUDE.md project rule still applies.

---

## Problem statement

Phase 5.1 shipped extraction infrastructure with three LLM adapter stubs (`OpusExtractor`, `OllamaExtractor`, `GenericLLMExtractor`) — all raising `NotImplementedError`. Phase 6.0 shipped the MCP server with an async extraction queue (`~/.calibra/queue.jsonl`) — drained by a no-op stub.

End-to-end dogfooding (May 4 evening) proved this works as plumbing but not as a useful memory layer:

> Calibra MCP successfully connected. Three observe_text calls. Regex caught 1 of 3 facts ("Calibra is a Bayesian belief network..."). Two facts ("I'm Hg", "I'm based in Orange County") landed in `~/.calibra/queue.jsonl` and never extracted, because the queue drainer is a no-op stub.

Phase 5.1b wires `claude -p` headless as the real LLM extractor. The user is on Claude Max — no API key. `claude -p` reuses the Max plan auth and works today, verified by:

```bash
$ echo "Extract triples from: I'm Hg, based in Orange County" | claude -p
(Hg, is, user)
(Hg, based_in, Orange County)
```

This is the same subprocess pattern Phase 6.1 already uses for LoCoMo (`benchmarks/locomo/claude_code_adapter.py`). 5.1b reuses that pattern in a new context.

---

## Architectural decision: why `claude -p`, not API, not Ollama

| Option | Auth | Cost | Latency | Status |
|---|---|---|---|---|
| Anthropic API direct | API key | Pay per call | ~1-2s | Requires separate billing line |
| Ollama + local model | None | Free | ~3-8s | Requires local install + 4GB+ RAM headroom |
| **`claude -p` headless** | **Max plan** | **$0 (within Max limits)** | **~5-15s** | **Works today, verified** |

The `claude -p` path is correct for this user this week. We can add the Anthropic API path later as a separate `OpusExtractor` once they're on Tier 1 paid API or have enterprise reasons to bypass `claude -p`. Ollama can stay a stub for now.

**Trade-off acknowledged in code comment:** `claude -p` is the slowest option. That is *exactly* why drain runs async (background thread) — turn latency stays unaffected.

---

## Hard rules

These are inviolable:

1. **NEVER add Co-Authored-By trailers.** The project rule in `CLAUDE.md` and the stripped `.claude/settings.json` templates apply. Verify after every commit:
   ```bash
   git log -1 --pretty=full | grep -i "co-author" || echo "OK no trailer"
   ```

2. **NO regressions.** All 501 existing tests must still pass after every commit.

3. **NO deletions of existing tests.** Adjust if the underlying behavior is intentionally changing; never silently remove.

4. **NO refactoring of `brain/core/`.** This phase only touches `brain/extraction/llm_adapters.py`, `brain/mcp/extraction_queue.py`, `brain/mcp/server.py`, and adds new test files.

5. **NEVER call `claude -p` synchronously inside `observe_text()`.** Synchronous turn-blocking on a 5-15s subprocess is unacceptable. Async only.

6. **Subprocess timeout: 60s per call.** Hard ceiling. If `claude -p` is hung, kill it and mark the queue item as failed.

7. **Bounded concurrency.** Maximum 2 concurrent `claude -p` calls. More than that risks rate-limit pushback and starves the user's interactive Claude Code session.

8. **Idempotent under crash/restart.** If the server dies mid-drain, the JSONL queue is the source of truth. Pending items survive restart. Already-applied items must not double-apply.

---

## Pre-flight invariants (run before touching code)

```bash
cd ~/brain-experiments
git branch --show-current        # → active-inference
git status --short               # → clean except .claude-flow/* runtime
git log --oneline -3             # → 304bbbf, 5cb85cf, f6a3e52
pytest brain/tests/ -q           # → 501 passed

# Verify claude -p works in this environment
echo "test" | claude -p          # → some response from Claude
which claude                     # → path to the binary
```

If any of those fail, stop and report. Do NOT proceed.

---

## Files modified

| File | Change |
|---|---|
| `brain/extraction/llm_adapters.py` | Replace `OpusExtractor` stub → keep as stub; add new `ClaudeCodeExtractor` class |
| `brain/mcp/extraction_queue.py` | Add `BackgroundDrainer` class; wire `ClaudeCodeExtractor` as default |
| `brain/mcp/server.py` | Start drainer on server boot; stop on shutdown; expose `drain_queue` MCP tool |
| `brain/mcp/tools.py` | Add `drain_queue` to `CalibraTools` (synchronous on-demand wrapper) |
| `brain/tests/test_claude_code_extractor.py` | NEW — 6 tests, all subprocess calls mocked |
| `brain/tests/test_background_drainer.py` | NEW — 6 tests, full drain lifecycle |

NO other files touched.

---

## Component 1 — `ClaudeCodeExtractor`

Location: `brain/extraction/llm_adapters.py` (extends the existing file, doesn't replace).

### Interface

```python
class ClaudeCodeExtractor(Extractor):
    """LLM extractor backed by `claude -p` headless mode.
    
    Reuses the Phase 6.1 subprocess pattern from
    benchmarks/locomo/claude_code_adapter.py. Works under any plan that
    has `claude` on PATH (Max plan, Pro plan, API plan with claude CLI).
    
    Slower than direct API (~5-15s per call) — must be drained async.
    """
    
    def __init__(
        self,
        claude_binary: str = "claude",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        model_flag: Optional[str] = None,  # None = use claude default
    ):
        ...
    
    def extract(self, text: str) -> List[Triple]:
        """Synchronous extraction call. Raises ExtractionError on failure."""
        ...
```

### Prompt template

The prompt fed to `claude -p` is a system-style instruction followed by the user text. It MUST request strict JSON-Lines output (one triple per line) so parsing is deterministic.

```
You are a knowledge-extraction service. Extract factual triples from the
input text. A triple is (subject, predicate, object) describing one fact.

Rules:
- Output one JSON object per line, no other text, no markdown fences.
- Each line has shape: {"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0-1.0}
- Subject and object are short noun phrases (1-5 words).
- Predicate is a snake_case relation: is_a, name, located_in, works_at, likes, dislikes, etc.
- confidence is your self-assessed certainty (0.0 = unsure, 1.0 = explicitly stated).
- If no triples can be extracted, output an empty response (no lines).
- Never wrap output in code fences. Never add commentary.

Input text:
<<<TEXT>>>
```

`<<<TEXT>>>` is replaced with the user's actual text.

### Output parsing

Parse line-by-line. For each line:

1. Strip whitespace.
2. If empty, skip.
3. If starts with `{` and ends with `}`, attempt `json.loads`.
4. If parsed dict has all four keys (`subject`, `predicate`, `object`, `confidence`), construct `Triple(subject=..., predicate=..., object=..., confidence=clamp(0.0, 1.0, float(confidence)), source=text[:200])`.
5. If parse fails or schema is wrong, log to `~/.calibra/extraction_errors.log` and skip this line.

The `claude -p` test from May 4 returned `(Hg, is, user)` style — NOT JSON. The prompt enforces JSON-Lines because it's harder for the model to misformat. If a model still drifts (returns markdown fences, extra prose), the line-by-line parser silently drops the bad lines and keeps the good ones. It does NOT crash the entire extraction.

### Subprocess invocation

```python
import subprocess

def extract(self, text: str) -> List[Triple]:
    prompt = self._build_prompt(text)
    
    for attempt in range(self.max_retries + 1):
        try:
            result = subprocess.run(
                [self.claude_binary, "-p"],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            if result.returncode != 0:
                # Stderr might say something useful; log it.
                self._log_error(text, result.stderr)
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)  # 1s, 2s, 4s backoff
                    continue
                return []
            return self._parse_output(result.stdout, text)
        except subprocess.TimeoutExpired:
            self._log_error(text, "timeout after {self.timeout_seconds}s")
            if attempt < self.max_retries:
                continue
            return []
        except FileNotFoundError:
            # `claude` not on PATH. Permanent failure, don't retry.
            raise ExtractionError(f"claude binary not found: {self.claude_binary}")
    
    return []
```

### Error handling

`ExtractionError` is a new exception class in `brain/extraction/base.py`:

```python
class ExtractionError(RuntimeError):
    """Raised when extraction can't be attempted (binary missing, etc).
    
    Recoverable failures (timeout, parse error, single-call failure) do
    NOT raise — they return [] and log to extraction_errors.log so the
    drainer can move past the queue item.
    """
    pass
```

Permanent failures (binary missing, OS-level errors) raise. Recoverable failures return `[]` and log.

### Tests for `ClaudeCodeExtractor` (6 tests)

All in `brain/tests/test_claude_code_extractor.py`. ALL `subprocess.run` calls MUST be mocked via `unittest.mock.patch`.

1. **`test_extract_parses_valid_jsonlines`** — mock returncode=0, stdout has 2 valid JSON lines, assert 2 Triples returned with correct fields.
2. **`test_extract_skips_malformed_lines`** — mock stdout has 1 valid line + 1 line with bad JSON + 1 empty line; assert 1 Triple returned, error logged.
3. **`test_extract_handles_empty_response`** — mock returncode=0, stdout empty; assert `[]` returned, no error.
4. **`test_extract_retries_on_failure_then_succeeds`** — first mock call raises `TimeoutExpired`, second returns valid JSON; assert succeeds with 1 Triple.
5. **`test_extract_returns_empty_after_max_retries`** — all calls timeout; assert `[]` returned, error logged.
6. **`test_extract_raises_when_binary_missing`** — mock raises `FileNotFoundError`; assert `ExtractionError`.

---

## Component 2 — `BackgroundDrainer`

Location: `brain/mcp/extraction_queue.py` (extends the existing file).

### Behavior

- Runs in a daemon thread spawned by the MCP server on boot.
- Polls `~/.calibra/queue.jsonl` every `poll_interval` seconds (default 30s).
- For each pending item, calls `extractor.extract(text)`.
- For each returned `Triple`, calls `tools.observe(...)` on the appropriate scope (the queue item carries its scope).
- Marks items as drained by rewriting the queue file with the drained items removed.
- Bounded concurrency via `threading.Semaphore(2)` — at most 2 concurrent `claude -p` invocations.
- Stops cleanly on `drainer.stop()` (sets a `threading.Event`, waits up to 65s for in-flight calls to finish).

### Interface

```python
class BackgroundDrainer:
    """Periodic background drainer for the extraction queue.
    
    Runs in a daemon thread. Stops cleanly on shutdown via stop()."""
    
    def __init__(
        self,
        queue: ExtractionQueue,
        tools: CalibraTools,
        extractor: Extractor,
        poll_interval: float = 30.0,
        max_concurrent: int = 2,
    ):
        self.queue = queue
        self.tools = tools
        self.extractor = extractor
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._semaphore = threading.Semaphore(max_concurrent)
        self._thread: Optional[threading.Thread] = None
    
    def start(self) -> None: ...
    def stop(self, timeout: float = 65.0) -> None: ...
    def drain_now(self, max_items: Optional[int] = None) -> int:
        """On-demand drain. Returns number of items processed."""
        ...
```

### Drain loop

```python
def _run_loop(self):
    while not self._stop_event.is_set():
        try:
            self.drain_now(max_items=10)  # cap per cycle
        except Exception as e:
            self._log_error(f"drain cycle failed: {e}")
        self._stop_event.wait(self.poll_interval)
```

### Idempotency

The queue file is JSON-Lines. Each line is one item:

```json
{"id": "uuid-here", "text": "...", "scope": "global|project", "queued_at": 1730000000.0, "status": "pending"}
```

Drain reads all lines → filters status=="pending" → for each, attempts extraction → on success, sets status="drained" → on failure (after retries), sets status="failed". After a drain cycle, the file is atomically rewritten with all items, statuses updated. `fcntl.flock` guards the rewrite. If the server crashes mid-drain, the next start re-reads the file; items that were "in flight" but not yet rewritten are still status="pending" and will be retried.

### Tests for `BackgroundDrainer` (6 tests)

All in `brain/tests/test_background_drainer.py`. Use a `MockExtractor` (already in `brain/extraction/mock.py`) — no real subprocess calls.

1. **`test_drain_now_processes_pending_items`** — queue 3 items, configure MockExtractor to return 1 Triple per item, call `drain_now()`, assert 3 returned, all 3 marked drained, 3 beliefs added to brain.
2. **`test_drain_now_skips_already_drained_items`** — pre-mark 1 item as drained, queue 2 pending; assert only 2 processed.
3. **`test_drain_now_marks_failed_items_after_retries`** — MockExtractor raises `ExtractionError`; assert item marked as failed (not retried indefinitely).
4. **`test_background_thread_starts_and_stops`** — start drainer, sleep briefly, stop drainer, assert thread is no longer alive.
5. **`test_concurrent_extractions_respect_semaphore`** — queue 5 items, configure MockExtractor to sleep 0.5s; assert at no point > 2 are running concurrently. (Use a counter + `threading.Lock`.)
6. **`test_idempotent_under_simulated_crash`** — manually corrupt the queue file mid-drain (write half a line); assert next `drain_now()` skips the corrupt line and processes valid ones.

---

## Component 3 — Server wiring

Location: `brain/mcp/server.py`.

Server boot sequence becomes:

```python
def main():
    config = CalibraConfig.from_env()
    tools = build_tools(config)
    
    # Phase 5.1b: real LLM extractor + background drainer
    extractor = ClaudeCodeExtractor()
    drainer = BackgroundDrainer(
        queue=tools.queue,
        tools=tools,
        extractor=extractor,
        poll_interval=30.0,
    )
    drainer.start()
    
    app = build_app(tools, drainer=drainer)  # drainer passed for shutdown hook
    
    try:
        app.run()  # FastMCP stdio loop
    finally:
        drainer.stop(timeout=65.0)
```

**On-demand drain MCP tool:** add to `tools.py` and register in `server.py`:

```python
# CalibraTools.drain_queue is already defined for the no-op extractor case;
# replace its body with:
def drain_queue(self, max_items: Optional[int] = None) -> dict:
    """Synchronously drain pending queue items. Returns count drained."""
    if self._drainer is None:
        return {"ok": False, "drained": 0, "error": "drainer not initialized"}
    n = self._drainer.drain_now(max_items=max_items or 100)
    return {"ok": True, "drained": n}
```

The MCP tool decorator in `server.py` exposes this as `calibra.drain_queue(max_items)`.

**No new tests for server wiring** — the drainer tests already cover the start/stop lifecycle, and the existing `test_mcp_server.py` covers tool registration. Add ONE assertion to `test_mcp_server.py` confirming `drain_queue` is in the registered tool list — that's the only addition.

---

## Configuration

New env vars (all optional, with defaults that work):

| Var | Default | Purpose |
|---|---|---|
| `CALIBRA_EXTRACTOR` | `"claude_code"` | One of: `claude_code`, `noop`, `mock` (for tests) |
| `CALIBRA_DRAIN_INTERVAL_SECONDS` | `30` | How often background thread polls |
| `CALIBRA_DRAIN_MAX_CONCURRENT` | `2` | Bounded concurrency on `claude -p` calls |
| `CALIBRA_DRAIN_DISABLED` | unset | If set to `"1"`, drainer doesn't start (useful for tests / manual mode) |

Document these in `brain/mcp/config.py` docstring.

---

## Execution order

Sequential. Each step ends with a green test run + commit + push. NO accumulation of local commits.

### Step 1 — `ClaudeCodeExtractor`
1. Edit `brain/extraction/base.py` to add `ExtractionError`.
2. Edit `brain/extraction/llm_adapters.py` to add `ClaudeCodeExtractor` class. Keep `OpusExtractor` and `OllamaExtractor` as stubs.
3. Write `brain/tests/test_claude_code_extractor.py` (6 tests, all subprocess mocked).
4. `pytest brain/tests/test_claude_code_extractor.py -q` → 6 passed.
5. `pytest brain/tests/ -q` → 507 passed.
6. Verify no co-author trailer would inject. Commit:
   ```
   Phase 5.1b.step1: ClaudeCodeExtractor wraps `claude -p` headless mode

   - Reuses the Phase 6.1 subprocess pattern (benchmarks/locomo/claude_code_adapter)
   - Strict JSON-Lines prompt + line-by-line parser; bad lines logged and skipped
   - Subprocess timeout 60s, exponential-backoff retry up to 2 times
   - ExtractionError raised only on permanent failures (binary missing); recoverable
     failures return [] and log to ~/.calibra/extraction_errors.log
   - 6 tests, all mocked (no real claude -p calls in CI)
   ```
7. Push.

### Step 2 — `BackgroundDrainer`
1. Edit `brain/mcp/extraction_queue.py` to add `BackgroundDrainer` class.
2. Write `brain/tests/test_background_drainer.py` (6 tests, MockExtractor only).
3. `pytest brain/tests/test_background_drainer.py -q` → 6 passed.
4. `pytest brain/tests/ -q` → 513 passed.
5. Commit `Phase 5.1b.step2: BackgroundDrainer with bounded concurrency + idempotent JSONL queue`. Push.

### Step 3 — Server wiring
1. Edit `brain/mcp/server.py` to start drainer on boot, stop on shutdown.
2. Edit `brain/mcp/tools.py` to wire `drain_queue` to the drainer.
3. Add 1 assertion to `test_mcp_server.py` confirming `drain_queue` is registered.
4. `pytest brain/tests/ -q` → 513 passed (no net new tests, just one assertion added).
5. Commit `Phase 5.1b.step3: wire ClaudeCodeExtractor + BackgroundDrainer into MCP server`. Push.

### Step 4 — End-to-end smoke test (manual, NOT a CI test)
1. Restart Claude Code so the MCP server picks up the new code.
2. In Claude Code, run:
   ```
   Use calibra.observe_text with text="I'm Hg, working on Calibra at ~/brain-experiments. I'm based in Orange County, California."
   ```
3. Wait 30-60 seconds.
4. Run:
   ```
   Use calibra.status to show queue depth.
   ```
   Queue depth should drop to 0.
5. Run:
   ```
   Use calibra.list_beliefs scope="global"
   ```
   Should show ≥3 new beliefs: `Hg_is`, `Hg_based_in`, plus whatever the regex caught earlier.
6. Document the result in `benchmarks/locomo/results/SMOKE_2026-MM-DD.md` (date of run).

If smoke test fails, do NOT push step 4. Report the specific failure mode (timeout, JSON parse error, queue not draining, etc.).

---

## Escalation rules

Stop and surface to the user if any of the following occur:

1. **`claude -p` is denied by the autonomy sandbox** when the agent tries to invoke it from inside the drainer. (Same blocker as Phase 6.2.) Likely fix: user grants `Bash(claude:*)` permission. Document the exact permission string.

2. **The JSONL queue file format conflicts with what's already there.** If existing queue items have a different shape than this spec describes, do NOT silently rewrite — surface the conflict.

3. **Test count drops.** Regression. Stop, identify which test broke, fix it OR ship the new component as `Phase 5.1b.partial` with the failing test commented out and a TODO. Don't barrel forward.

4. **`subprocess.run` of `claude -p` returns stdout/stderr that suggests rate-limit hit.** Stop the drainer, log a warning, return. The user's interactive Claude Code session matters more than completing this run.

5. **The prompt elicits hallucinated triples** (e.g., model invents facts that weren't in input text). This is a model-behavior issue and not solvable in this phase — but document occurrences and surface to user. Phase 5.2 (governance) is where this gets fixed.

---

## What this phase deliberately does NOT do

These are explicitly out of scope and should NOT be added to this phase:

- **Phase 5.2 governance pipeline** (3-stage filter for evidence + logical + evolutionary intent). Separate phase. Don't smuggle it in.
- **Anthropic API direct integration.** Future phase, after user has API spend.
- **Ollama wiring.** Stays a stub until a user actually runs a local model. Don't pre-wire.
- **Extraction quality benchmarks.** No "compare extractor A vs B on N examples" infrastructure. That's a Phase 5.x evaluation phase.
- **Streaming output from `claude -p`.** Subprocess-blocking only. Streaming would complicate parsing for marginal latency benefit.
- **Multi-turn conversational extraction.** Single prompt → single output. No follow-up calls per text.

---

## Final report shape

When all four steps are done, the agent reports:

```
Final Report — Phase 5.1b

Commits (in order, all pushed to active-inference):
- <hash> — Phase 5.1b.step1: ClaudeCodeExtractor
- <hash> — Phase 5.1b.step2: BackgroundDrainer
- <hash> — Phase 5.1b.step3: server wiring + on-demand drain tool

Tests: 501 → 513 (+12 net). Zero regressions.

Smoke test: <PASS / FAIL with details>

Architectural decisions of note:
- [list any best-judgment calls made under autonomy]

Co-author trailer check: zero injected (verified after each commit).

Outstanding for next phase:
- Phase 5.2 governance (3-stage filter)
- Anthropic API direct extractor (if/when user has API spend)
- Ollama wiring (if/when user installs local model)
```

---

## Why this matters

After 5.1b lands, Calibra MCP is a **useful daily-driver memory layer**, not just plumbing. The user can type natural English at Claude Code, the regex catches the easy cases instantly, the LLM catches the rest within a minute, and queries return real beliefs about real things. The OMNIX MVP becomes shippable. The blog post "Bayesian Calibration is the Missing Half of Agent Memory" becomes writable with a working demo. The YC application becomes a working product, not a roadmap.

This is the unlock.

---

```
Pre-flight    : 501 tests, branch active-inference, claude -p verified working
Step 1        : ClaudeCodeExtractor — 6 tests, +6 → 507
Step 2        : BackgroundDrainer   — 6 tests, +6 → 513
Step 3        : Server wiring       — 1 assertion added, no net new tests
Step 4        : Smoke test (manual) — verify end-to-end in live Claude Code
Final         : 513 passing, three commits pushed, smoke test PASS
```

Ship it.
