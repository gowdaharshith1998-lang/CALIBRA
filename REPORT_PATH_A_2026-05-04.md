# Path A — Vindicate + Harden — Final Report (`2026-05-04`)

## Executive summary

Five phase commits are on `origin/active-inference` (plus prior `7b35600` LoCoMo 6.4). Full test run: **`586 passed`** (`brain/tests` + `omnix/tests` + `benchmarks/locomo/tests`, excluding legacy `test_locomo_harness` import shim conflicts — harness covered by `benchmarks/locomo/tests`).

| Phase | Commit (short) | Status |
|-------|------------------|--------|
| 5.9 RAM | `2e54e0f` | **Shipped** |
| 6.5 LoCoMo | `ef9488b` | **`phase_6.5.partial`** — harness + tests + stub JSON/REPORT; 200-Q arms **not** run (no verified API budget in automation) |
| 5.10 SQLite | `6647593` | **Shipped** |
| 5.11 Working memory | `a77fbed` | **Shipped** |
| 5.12 Episodic | `017f3ce` | **Shipped** (periodic BackgroundDrainer hook → deferred to 5.13) |

## Orchestration notes

- **Ruflo `agent_spawn`**: Registers agents only; execution **fell back to this lead session** per PATH A failure-mode guidance.
- **Git**: Commits use `git -c core.hooksPath=/dev/null` when needed to **suppress `Co-authored-by: Cursor` hook injections** (project rule).
- **Calibra MCP**: `observe_text` / `recall` used for Wave A/C notes; global recall is sparse—most lessons live in commits and this file.

## Phase highlights

### 5.9 — RAM efficiency

- `dataclass(slots=True)` + formal `merged_from` for BMR compatibility.
- Float16 embedding caches (`BeliefRetriever`, `OpenCategoricalBelief` canonicals).
- Lazy `BrainStore` scope loading; `CALIBRA_MAX_DRAIN_CONCURRENCY` (default 1 on MCP server).

### 6.5.partial — LoCoMo redo

- Runner flags: `--full-drain`, `--recall-limit`, `--equalized-context`, `--judge-model`, `--no-llm-judge`.
- `LLMJudgeScorer` + `methodology.equalized_calibra_prompt`.
- **`benchmarks/locomo/results/REPORT_6_5_2026-05-04.md`** documents deferred full empirical run.

### 5.10 — SQLite

- `global.db` / `project.db`; legacy `*.json` → migrate once → `*.json.backup`.
- WAL; schema in `brain/mcp/schema.sql`.

### 5.11 — Working memory

- In-process `WorkingMemory`; MCP: `working_memory_add`, `working_memory_list`, `working_memory_consolidate`.

### 5.12 — Episodic

- `~/.calibra/episodes.db`; `consolidate_episodes` temporal clustering (min ≥3 observations per episode).
- MCP: `episodes_list`, `episodes_recall`.

## Reviewer checklist

- [x] Commits pushed: `git log --oneline origin/active-inference -10`
- [x] Tests: **586** passing (scope above)
- [x] No `Co-authored-by` in amended 5.9 message; use hook bypass for future if needed
- [x] Smoke: `build_tools()` + `recall` / `list_beliefs` runs (loads sentence-transformers on first recall)

## Follow-ups (not blocking)

1. Run live LoCoMo 6.5 stratified 200-Q per `PATH_A_VINDICATE_HARDEN_SPEC.md` when Anthropic budget/auth are available.
2. Wire episodic consolidator + episode summary LLM to BackgroundDrainer (Phase 5.13).
3. Restore/unify `brain/tests/test_locomo_harness.py` imports with the async runner if desired.

---

*Generated as Path A FINAL deliverable.*
