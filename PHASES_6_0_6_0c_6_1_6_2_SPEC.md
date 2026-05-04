# PHASES 6.0 + 6.0c + 6.1 + 6.2 — Calibra MCP + Agent Library Bootstrap + LoCoMo Empirical Validation

This is a four-phase build that ends with:
1. A working Calibra MCP server attached to Claude Code
2. Calibra bootstrapped with the Ruflo agent library (98 specialists)
3. A LoCoMo benchmark harness driving Claude Code headless
4. A real LoCoMo number for Calibra-on-Claude vs Claude-baseline

**Authority:** Full autonomy. Make decisions, ship results, web-search
2025-2026 papers when non-obvious, document citations in commit messages.
Hard-stop ONLY for things that would invalidate prior phases (4b through
5.1), delete tests, or fundamentally change Calibra's architecture.

**Critical rules — non-negotiable:**

1. **NEVER add `Co-Authored-By:` trailers.** Commits authored by Hg only.
   This is in CLAUDE.md as a project rule. The `.claude/settings.json`
   attribution templates have been removed (commits `275dd59`, `10a95f8`).
   If a Ruflo helper still tries to inject one, strip it before committing.
2. **Test count must only INCREASE.** No deletions, no skips. Baseline 448
   must be preserved by every phase.
3. **Each phase commits separately and atomically.** If any phase fails,
   the previous phase's commit stays clean.
4. **Push after each commit.** No accumulating local commits. Run
   `git push origin active-inference` after every `git commit`.

---

## Pre-flight invariants

Before any work:

1. Branch `active-inference`, working tree clean (only Ruflo runtime
   untracked is OK)
2. Most recent commit is `10a95f8` "Remove RuFlo PR attribution template"
   (or later)
3. `pytest brain/tests/ -q` shows **448 passing, 0 failing**
4. Branch is up to date with origin
5. `claude --version` works (Claude Code CLI available for headless use)

If any fail, STOP and report.

---

## PHASE 6.0 — Calibra MCP server

**Files created:**
- `brain/mcp/__init__.py`
- `brain/mcp/server.py` — main MCP server entry point
- `brain/mcp/tools.py` — MCP tool implementations
- `brain/mcp/persistence.py` — global + per-project brain loading/saving
- `brain/mcp/extraction_queue.py` — async LLM extraction queue
- `brain/mcp/hooks.py` — post-turn ingestion hook handler
- `brain/mcp/config.py` — config loader (scope rules, extraction settings)
- `brain/tests/test_mcp_server.py` — server lifecycle tests
- `brain/tests/test_mcp_tools.py` — per-tool tests
- `brain/tests/test_mcp_persistence.py` — global/project merging tests

**Files modified:**
- `pyproject.toml` (or equivalent) — add `mcp` package as dependency
- `.mcp.json` (project root) — register Calibra MCP server alongside ruflo

### Architecture references (web-research authority)

For the MCP server architecture, consult these reference implementations:
- The official Anthropic MCP Python SDK examples
- `ruvnet/qudag-mcp` (Rust MCP for QuDAG; pattern reference)
- `ruvnet/dynamo-mcp` (MCP project management; lifecycle reference)
- The `omnix` MCP server already running locally at `/home/harsh/omnix`
  (closest pattern; shares the same Python + sqlite design)

Choose the architectural pattern that best fits Python and Calibra's
existing structure. Don't copy code wholesale; understand the patterns
and adapt. Cite chosen sources in the commit message.

### Architecture

**Brain scope (HYBRID — global + per-project overlays):**

- Global brain: `~/.calibra/global.json` — persistent across all projects
- Per-project brain: `<cwd>/.calibra/project.json` — only this project
- Detection: server reads `MCP_PROJECT_DIR` env var or falls back to `cwd`
- Query merging: `recall(topic)` returns top-K from union of (global + project),
  ranked by combined score (similarity × confidence × reliability)
- Observe routing: by default writes to PROJECT brain. A new MCP tool
  `calibra.observe_global(...)` writes to global. Promotion path: if a
  belief shows up in 3+ projects, auto-promote to global (Phase 6.0b — out
  of scope for v1; document the hook point only).

**Extraction (HYBRID — regex sync, LLM async):**

- On every passive ingestion (post-turn hook):
  1. Run RegexExtractor synchronously. Found triples observed immediately.
  2. Append the raw turn text to `extraction_queue` (in-memory + persisted to
     `~/.calibra/queue.jsonl`)
  3. A background thread (or async task) drains the queue, calls the
     configured LLM extractor (use `GenericLLMExtractor` with a callable
     that defaults to a no-op stub for v1; wire to Claude Code in 6.1)
  4. LLM-extracted triples observed when ready, deduplicated against
     regex-extracted triples by (subject, predicate) match

**Tools exposed:**

- `calibra.observe(hint, value, scope="project")` — direct programmatic observation
- `calibra.observe_text(text, scope="project")` — feeds text to RegexExtractor (sync) + queues for LLM extraction (async)
- `calibra.observe_global(hint, value)` — explicitly write to global brain
- `calibra.query(belief_name, value=None)` — returns CalibrationResult
- `calibra.recall(topic, limit=5, include_global=True)` — top-K relevant beliefs
- `calibra.status()` — brain stats: `{n_beliefs_global, n_beliefs_project, mean_confidence, mean_reliability, n_high_confidence, n_volatile, queue_depth}`
- `calibra.list_beliefs(scope="project", limit=50, min_confidence=0.0)` — inspection
- `calibra.forget(belief_name, scope="project")` — explicit deletion

Tool input/output schemas must use proper MCP type annotations.

### Persistence

- v1 uses JSON files (matches existing `brain/memory/persistence.py`)
- Auto-save every 10 observations OR every 60 seconds, whichever first
- File locking on save (use `fcntl.flock` on Linux) to prevent corruption
- Load on server start. If file is corrupt, log error and start with empty
  brain (do NOT crash). Log path: `~/.calibra/load_errors.log`.

### Tests (~25 tests, target +25 → 473 total)

- `test_mcp_server.py` (~6 tests) — server lifecycle, tool registration,
  concurrent calls, malformed input, brain load/save
- `test_mcp_tools.py` (~12 tests) — each tool with valid + invalid args,
  recall merging, scope routing
- `test_mcp_persistence.py` (~7 tests) — global/project loading, auto-save,
  file locking, corrupt JSON handling, round-trip integrity

### Acceptance criteria for 6.0

- [ ] All ~25 new tests pass
- [ ] `pytest brain/tests/ -q` shows **473 passing**
- [ ] `.mcp.json` has both `claude-flow` and `calibra` entries
- [ ] Manual test: `claude` starts, `/mcp` shows calibra connected
- [ ] Manual test: in a Claude Code session, "remember that I work at
      Anthropic" → `calibra.observe` gets called, belief lands in project brain
- [ ] No co-author trailer in commit message
- [ ] Commit:
```
Phase 6.0: Calibra MCP server (hybrid global+project, regex+async LLM)

Exposes Calibra as an MCP server with eight tools (observe, observe_text,
observe_global, query, recall, status, list_beliefs, forget). Brain scope
is hybrid: global ~/.calibra/global.json plus per-project
<cwd>/.calibra/project.json, merged at query time.

Extraction is hybrid: RegexExtractor runs synchronously on observe_text,
LLM extraction queues asynchronously via extraction_queue.jsonl for later
processing. Phase 6.1 wires the LLM extractor.

Architecture references: [cite the actual ones used after research].

Test count: 448 → 473.
```

### Escalation rules for 6.0

Stop and ask if any of:
- The MCP Python SDK isn't installable via pip
- File locking has portability issues
- The brain merge ranking produces obviously-wrong results
- Adding `mcp` as a dependency conflicts with existing pyproject.toml

Best-judgment OK for:
- Tool naming refinements
- Internal helper structure
- Test fixture style

---

## PHASE 6.0c — Bootstrap Calibra with the Ruflo agent library

This phase makes Calibra immediately useful by ingesting Ruflo's 98
specialist agent definitions. Calibra learns "what agents exist and
when each is used." Becomes queryable as a routing helper.

**Files created:**
- `brain/mcp/agent_library.py` — agent file parser + ingestion logic
- `scripts/bootstrap_agent_library.py` — runnable script that ingests on demand
- `brain/tests/test_agent_library.py` — ingestion + routing tests

**Files modified:**
- `brain/mcp/tools.py` — add `calibra.recall_agent(task_description)` tool
- `brain/mcp/server.py` — register the new tool

### What this phase does

1. **Parse all `.claude/agents/**/*.md` files** (98 markdown specialists).
   Each file describes one agent: its name, when to use it, what it does,
   what tools it has access to, related agents.

2. **Generate triples per agent.** For each agent file, extract:
   - `(agent_name, is_a, agent)` — type assertion
   - `(agent_name, specialty, ...)` — what it does
   - `(agent_name, used_for, ...)` — when it's used
   - `(agent_name, category, ...)` — which directory it lives in
   (.claude/agents/{category}/...)
   - `(agent_name, related_to, ...)` — cross-references to other agents

3. **Ingest into the GLOBAL brain** via `calibra.observe_global` (these
   are facts about the toolchain, not project-specific).

4. **Add new MCP tool `calibra.recall_agent(task_description, limit=5)`:**
   - Embeds the task description
   - Queries the global brain for top-K agents whose specialty/used_for
     beliefs are most similar
   - Returns ranked agent names with their specialty descriptions and
     confidence scores
   - This becomes the routing-decision helper

### Tests (~8 tests, target +8 → 481 total)

- `test_agent_library_parses_all_98_files` — every file in
  `.claude/agents/` produces at least one triple, no parse errors
- `test_ingestion_writes_to_global_scope` — agents land in global, not project
- `test_recall_agent_returns_specialists` — `recall_agent("write unit tests")`
  returns testing agents (tdd-london-swarm, tester, production-validator, etc.)
- `test_recall_agent_returns_architects` — `recall_agent("design the system architecture")`
  returns architecture agents
- `test_recall_agent_returns_security` — `recall_agent("audit for security vulnerabilities")`
  returns security agents
- `test_recall_agent_handles_no_match` — meaningless query returns empty or
  low-confidence results without crashing
- `test_recall_agent_includes_metadata` — results include category, related
  agents, specialty description
- `test_re_ingestion_is_idempotent` — running ingestion twice doesn't
  duplicate beliefs (use existing dedup)

### Acceptance criteria for 6.0c

- [ ] Bootstrap script runs cleanly: `python scripts/bootstrap_agent_library.py`
- [ ] All 98 agent files ingest successfully (or fewer if some are malformed
      — log and skip, don't crash)
- [ ] Global brain `~/.calibra/global.json` has at least 200+ beliefs after
      ingestion (98 agents × ~3-5 triples each)
- [ ] All ~8 new tests pass
- [ ] `pytest brain/tests/ -q` shows **481 passing**
- [ ] Manual test: in Claude Code, "what agent should review code for security?"
      returns the security-architect / security-auditor agents
- [ ] No co-author trailer
- [ ] Commit:
```
Phase 6.0c: bootstrap Calibra with the Ruflo agent library

Ingests the 98 specialist agent definitions in .claude/agents/ into
Calibra's global brain. Each agent becomes a set of beliefs about
specialty, use cases, category, and cross-references.

Adds calibra.recall_agent(task_description) MCP tool: returns top-K
relevant agents for a given task. Calibra becomes a metacognitive
routing helper for the agent library.

Test count: 473 → 481.
```

### Escalation rules for 6.0c

Stop and ask if:
- Markdown structure varies wildly across agents (would need per-format parsers)
- Some agents have no parseable specialty (extraction fails for >20% of files)

Best-judgment OK for:
- Predicate naming (is_a vs type, specialty vs does)
- How to handle multi-line specialty descriptions
- Which agent metadata fields matter most

---

## PHASE 6.1 — LoCoMo benchmark harness

**Files created:**
- `benchmarks/__init__.py`
- `benchmarks/locomo/__init__.py`
- `benchmarks/locomo/dataset.py` — LoCoMo dataset loader
- `benchmarks/locomo/runner.py` — eval loop driver
- `benchmarks/locomo/scorer.py` — answer scoring against ground truth
- `benchmarks/locomo/calibra_adapter.py` — wraps Calibra MCP for memory ops
- `benchmarks/locomo/claude_code_adapter.py` — invokes `claude -p` headless
- `brain/tests/test_locomo_harness.py` — unit tests for harness components

### Eval framework references

For LoCoMo harness design and scoring methodology, consult:
- The official LoCoMo paper for the canonical metric (F1 + J-score)
- `ruvnet/agentic-flow` (cost tracking patterns useful for monitoring)
- `ruvnet/GenAI-Superstream` (dual-benchmarking patterns for two-arm
  comparisons)
- Any 2025-2026 LongMemEval implementations as supplementary reference

Output format must be JSON-parseable so downstream scripts can analyze.

### Dataset

LoCoMo is published. The harness must:
1. Detect if dataset is at `~/.calibra/datasets/locomo/`. If yes, use it.
   If no, download from the official source (web-search current canonical
   URL).
2. Validate: 50 conversations, 81 questions, ground truth answers.
3. Cache-friendly so re-runs don't re-download.

If dataset can't be obtained (network issue, license required), STOP and
report. Don't fake it.

### Architecture

For each LoCoMo conversation:
1. Reset Calibra to a fresh project brain
2. Feed each turn of the conversation to `calibra.observe_text(turn)`
3. After all turns, for each question on this conversation:
   a. Call `calibra.recall(question_topic)` to get relevant beliefs
   b. Format prompt: `"Context: {recalled_beliefs}\n\nQuestion: {question}\n\nAnswer:"`
   c. Send to Claude Code via headless: `claude -p "{prompt}"`
   d. Parse answer
   e. Score against ground truth (F1 + semantic equivalence + J-score)
4. Aggregate across all conversations + questions

The harness must support TWO comparison runs:
- **Calibra-on-Claude**: full pipeline above
- **Claude-baseline**: skip Calibra entirely, just feed conversation as
  context window + question to Claude

Output: per-question scores, per-conversation scores, aggregate F1 and
J-score for both arms.

### Tests (~10 tests, target +10 → 491 total)

These test the HARNESS, not run the full benchmark:
- Dataset loader returns expected structure on a synthetic mini-dataset
  (3 conversations, 5 questions)
- Calibra adapter wraps observe/recall correctly
- Claude Code adapter invokes `claude -p` and captures stdout (mock
  subprocess for testing)
- Scorer matches answers correctly (exact, F1, semantic-equivalence)
- End-to-end on synthetic mini-dataset produces a score
- Two arms produce two distinct scores
- Resume capability: interrupted run can resume
- Output format is JSON, parseable downstream
- Rate-limit retry with exponential backoff
- Per-conversation Calibra reset works

### Acceptance criteria for 6.1

- [ ] All ~10 new tests pass
- [ ] `pytest brain/tests/ -q` shows **491 passing**
- [ ] Synthetic mini-dataset run produces sensible scores
- [ ] No actual LoCoMo run yet — that's 6.2
- [ ] No co-author trailer
- [ ] Commit:
```
Phase 6.1: LoCoMo benchmark harness (Claude Code as answering model)

Builds benchmarks/locomo/ harness: dataset loader, eval runner, scorer,
Calibra adapter (uses MCP), Claude Code adapter (uses `claude -p`
headless). Supports two comparison arms: Calibra-on-Claude vs
Claude-baseline.

Tested against a synthetic mini-dataset (3 conversations / 5 questions).
The actual LoCoMo run is Phase 6.2.

Test count: 481 → 491.
```

### Escalation rules for 6.1

Stop and ask if:
- LoCoMo dataset can't be obtained
- `claude -p` headless mode doesn't work as documented
- Subprocess-based LLM calls have unacceptable latency (>30s per call)

Best-judgment OK for:
- Scoring metric details (F1 with semantic equivalence is fine)
- Dataset path conventions
- Output format

---

## PHASE 6.2 — Run LoCoMo, produce a number

**Files created:**
- `benchmarks/locomo/results/run_2026-05-04.json` — raw results
- `benchmarks/locomo/results/REPORT_2026-05-04.md` — summary

**No code changes**, just running the harness.

### Execution

1. `python -m benchmarks.locomo.runner --arm claude-baseline --output
   results/run_2026-05-04.json`
2. `python -m benchmarks.locomo.runner --arm calibra-on-claude --output
   results/run_2026-05-04.json --append`
3. Generate REPORT.md

If the run hits Claude Code rate limits, the harness auto-retries with
exponential backoff. After 3 retries, log failure and continue with
remaining questions (don't crash the whole run).

### Acceptance criteria for 6.2

- [ ] Both arms complete (or partially complete with documented failures)
- [ ] REPORT.md has aggregate F1 + J-score for both arms
- [ ] At least 5 sample questions shown side-by-side
- [ ] Honest commentary: which questions Calibra helped on, which it didn't,
      what failure modes appeared
- [ ] No co-author trailer
- [ ] Commit:
```
Phase 6.2: LoCoMo benchmark run — Calibra-on-Claude vs Claude-baseline

Empirical validation of Calibra as an MCP-attached memory layer for Claude
on LoCoMo. Both arms run via the harness from Phase 6.1.

Results in benchmarks/locomo/results/run_2026-05-04.json. Human-readable
summary in REPORT_2026-05-04.md including aggregate scores, per-question
comparisons, and honest commentary on failure modes.
```

### Escalation rules for 6.2

Stop and ask if:
- Either arm crashes more than 20% of questions
- Aggregate score is suspiciously identical between arms
  (suggests Calibra isn't actually being used)

Best-judgment OK for:
- Sample question selection in REPORT.md
- How to phrase commentary

---

## RUFLO-SPECIFIC NOTES

You're running this through Ruflo. Two known issues:

1. **Co-author trailer injection.** The `.claude/settings.json` attribution
   templates have been stripped. CLAUDE.md has the rule. Before EVERY
   `git commit`, scan the proposed message for `Co-Authored-By:` and
   strip it if present. If you commit one anyway, immediately amend.

2. **Spawned subagent permissions.** The 8-agent pipeline collapsed
   earlier because spawned subagents lacked Bash/Edit. Auto-mode (Shift+Tab)
   is the workaround. Verify auto-mode is on at session start.

If Ruflo swarming fails, fall back to single-agent sequential execution.
Don't waste time debugging swarm coordination — the benchmark number
matters more than the swarm topology.

---

## Final report

When all four phases complete OR you stop:

- Four commit hashes (6.0, 6.0c, 6.1, 6.2) — or fewer if any phase stopped
- Final test count (target 491)
- Aggregate LoCoMo scores for both arms
- Sample-question highlights
- Honest analysis: did Calibra-on-Claude beat Claude-baseline? By how
  much? On which question types?
- Did `calibra.recall_agent` produce sensible results when manually tested?
- Architectural decisions made via best-judgment (with reasoning)
- Decisions made via web search (with citations to actual sources used)
- Any Ruflo-specific failures encountered

Leave the report in the Claude Code session. Do NOT modify
`LAB_NOTEBOOK.md` — Hg writes those entries personally.

---

## Out of scope for ALL four phases

- Modifying anything in `.claude-flow/`, `.claude/`, `.swarm/`, or `ruvector.db`
- Modifying `LAB_NOTEBOOK.md`
- Adding new pip dependencies beyond `mcp` and its transitives
- Wiring Calibra MCP to a non-Claude LLM (future phase)
- Generating a real (non-synthetic) calibration dataset for 4e (deferred)
- Refactoring existing Calibra core code beyond what's strictly required
- Touching `brain/memory/persistence.py` (the MCP layer has its own)
- Cross-project belief promotion (deferred to Phase 6.0b)
- Modifying agent files in `.claude/agents/` (we read them, don't write)
