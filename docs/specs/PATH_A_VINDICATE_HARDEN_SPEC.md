# Path A — Calibra Vindicate + Harden Spec

**Phases:** 6.5 LoCoMo redo · 5.9 RAM efficiency · 5.10 SQLite migration · 5.11 working memory · 5.12 episodic consolidation

**Goal:** Fix the empirical hole (LoCoMo F1=0.0046), eliminate the RAM ceiling, and ship the working-memory primitive that makes Layer 2 brain architecture possible.

**Branch:** `active-inference`
**Baseline:** 555 brain tests + 8 omnix tests = 563 passing
**Target:** ~640+ tests across 5 commits, all pushed
**Estimated wall-clock:** 8-14 hours of orchestrated execution
**IDE:** Cursor 3.0 with Ruflo + Calibra MCPs connected
**Skills active:** `/godmode-engineer-prompter` invoked at start of every phase
**Co-author trailer rule:** NEVER add. Verify after every commit.

---

## Orchestration shape — three waves

```
WAVE A (parallel, 2 agents, ZERO file overlap)
├── phase_6_5_locomo_redo     → benchmarks/locomo/ (modify) + new methodology files
└── phase_5_9_ram_efficiency  → brain/core/ (lazy-load + __slots__) + brain/mcp/

  ↓ both commits pushed, lessons written to calibra

WAVE B (sequential, 1 agent, infrastructure foundation)
└── phase_5_10_sqlite_migration  → brain/core/persistence.py refactor (touches everything)

  ↓ commit pushed, full test suite run

WAVE C (parallel, 2 agents, ZERO file overlap)
├── phase_5_11_working_memory     → brain/working_memory/ (NEW)
└── phase_5_12_episodic_consol    → brain/episodic/ (NEW) + uses 5.7 consolidator

  ↓ both commits pushed

FINAL
└── reviewer  → read-only summary, queries calibra
```

**Why these waves:**

- **6.5 + 5.9 parallel:** benchmark work touches `benchmarks/locomo/` only; RAM work touches `brain/core/` and `brain/mcp/`. Zero overlap.
- **5.10 sequential:** SQLite migration touches `persistence.py` which is imported everywhere. Doing this in parallel with anything causes merge hell.
- **5.11 + 5.12 parallel:** working memory is a NEW module; episodic memory is a NEW module. Disjoint.
- **Each wave runs after previous completes** — git log is the coordination mechanism.

**Parallelism savings:** ~3-4 hours from running two agents at once on Wave A and Wave C.

**Failure mode protection:** if a Wave A or C spawned sub-agent dies silently (Ruflo's 4c.1b/4c.2 failure mode), lead orchestrator falls back to executing that phase from its own session. No time wasted reviving dead sub-agents.

---

## Hard rules (apply to every phase)

1. **NEVER add Co-Authored-By trailers.** Verify after every commit:
   ```bash
   git log -1 --pretty=full | grep -i "co-author" || echo "OK no trailer"
   ```
2. **NO regressions.** Every phase ends with `pytest brain/tests/ omnix/tests/ -q` showing 0 failures.
3. **NO deletions of existing tests.** Update assertions if behavior intentionally changes; don't delete.
4. **Push after every phase commits.** No local accumulation.
5. **`CALIBRA_DRAIN_DISABLED=1` for all test runs.**
6. **Pre-flight before every phase:**
   ```bash
   cd ~/brain-experiments
   git branch --show-current             # → active-inference
   git status --short                    # → clean except Ruflo runtime
   git log --oneline -3                  # → confirm previous commit at HEAD
   pytest brain/tests/ omnix/tests/ -q   # → previous test count, 0 failing
   ```
7. **Calibra check-in at start of phase:** `calibra.recall(query="<phase name and key technique>")`.
8. **Best-judgment under autonomy.** Make the call, document in commit, move on. Hard-stop ONLY for things that would invalidate prior phases (5.1b–7.0), delete tests, or fundamentally change Calibra.
9. **Research authority active.** Web-search 2025-2026 papers/docs when stuck >2 attempts. Time-box at 30 min per stuck point. Cite in commit.
10. **If a phase is impossible as specified, ship `phase_X.partial`.** Document deferred, move on.
11. **Calibra write-back at end of phase:** `calibra.observe_text("Phase X shipped. Decisions: ... Citations: ... Surprises: ...")`.
12. **Skill invocation at start of every phase:** `/godmode-engineer-prompter`.

---

# Phase 6.5 — LoCoMo redo (vindicate Calibra) — WAVE A

## Problem statement

Phase 6.4 shipped F1=0.0046 for Calibra-on-Sonnet vs 0.1439 for Sonnet-baseline. The diagnosis: Calibra was capped at 50 turns/conversation while baseline got the full 300+ turn transcript. Information budget mismatch, not architecture failure.

Phase 6.5 fixes the comparison:
- Full-drain extraction (no turn cap) using Haiku 4.5 to keep cost <$30
- Higher recall limit (15 beliefs, not 5)
- LLM-as-judge scorer (string-match F1 unfairly penalizes paraphrased correct answers)
- Equalized information budget (calibra arm gets full transcript context AS WELL AS recall)

## Files to create / modify

| File | Change |
|---|---|
| `benchmarks/locomo/runner.py` | Modify — add `--full-drain` flag, raise recall limit |
| `benchmarks/locomo/scorer.py` | Add `LLMJudgeScorer` class with Sonnet-as-judge |
| `benchmarks/locomo/methodology.py` | NEW — equalized-budget logic |
| `benchmarks/locomo/results/REPORT_6_5_<date>.md` | NEW — full results |
| `benchmarks/locomo/results/raw_baseline_6_5.json` | NEW |
| `benchmarks/locomo/results/raw_calibra_6_5.json` | NEW |
| `benchmarks/locomo/tests/test_llm_judge_scorer.py` | NEW — 6 tests |
| `benchmarks/locomo/tests/test_methodology.py` | NEW — 4 tests |

## Pre-flight (gating)

```bash
echo "test" | claude -p           # claude -p must work
ls ~/.calibra/datasets/locomo/    # dataset must be present from 6.3/6.4
```

Verify ≥$30 in Anthropic Max overage credits before run starts.

## Run protocol

```bash
cd ~/brain-experiments

# Sample 200 stratified questions across all 10 conversations × 5 categories
python -m benchmarks.locomo.stratified_sample \
  ~/.calibra/datasets/locomo/locomo.json \
  ~/.calibra/datasets/locomo/locomo_200.json \
  --n 200 --seed 42

# Baseline arm — Sonnet, full transcript (unchanged from 6.4)
python -m benchmarks.locomo.runner \
  --arm claude-baseline \
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \
  --output benchmarks/locomo/results/raw_baseline_6_5.json \
  --concurrency 10 \
  --judge-model claude-sonnet-4-6

# Calibra arm — Haiku extraction full-drain, Sonnet answering, recall limit 15
CALIBRA_EXTRACTION_MODEL=claude-haiku-4-5 \
python -m benchmarks.locomo.runner \
  --arm calibra-on-claude \
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \
  --output benchmarks/locomo/results/raw_calibra_6_5.json \
  --concurrency 10 \
  --full-drain \
  --recall-limit 15 \
  --equalized-context \
  --judge-model claude-sonnet-4-6
```

## Required report sections

REPORT_6_5_<date>.md MUST contain:

1. **Headline:** F1 EM J-score per arm with 95% CI bootstrap (n=10000 paired)
2. **Δ paired:** mean F1 Δ with 95% CI
3. **Per-category breakdown:** F1 per arm × per category × Δ
4. **What changed from 6.4:** explicit table comparing methodology decisions
5. **Latency per arm:** median, p95
6. **Calibra brain state:** n_beliefs distribution after full-drain ingestion
7. **5 examples where calibra wins, 5 where baseline wins**
8. **Cost actual vs estimated**
9. **Honest assessment:** does this vindicate the architecture?

## Architectural escalations

- If full-drain takes >$25 budget, sample 100 questions instead of 200. Document.
- If LLM-judge disagrees with string-match by >20%, run both, report both, document divergence.
- If Calibra still loses after full-drain, do NOT keep trying methodology changes. Ship the partial honestly. The architectural claim has empirical limits.

## Calibra write-back

```
calibra.observe_text("Phase 6.5 LoCoMo redo. Methodology: full-drain Haiku
extraction, recall limit 15, equalized context, LLM-judge scorer.
Result: Calibra F1=X.XX vs baseline F1=Y.YY, delta +Z.ZZ. Vindication: <yes|partial|no>.
What changed from 6.4: full drain instead of 50-turn cap. Cost: $XX.")
```

## Commit message template

```
Phase 6.5: LoCoMo redo with full-drain Haiku extraction (vindicate Calibra)

Headline:
  Calibra-on-Sonnet:    F1=X.XX (95% CI [a, b]), J-score=...
  Sonnet-baseline:      F1=Y.YY (95% CI [c, d]), J-score=...
  Δ F1 (paired):        +Z.ZZ (95% CI [e, f], p<0.0X)

Methodology fixes from 6.4 (which scored Calibra 0.0046):
- Full drain (no 50-turn cap) → Haiku 4.5 extraction to keep cost <$30
- Recall limit 15 (not 5) → broader retrieval
- LLM-judge scorer (Sonnet) → fair to paraphrased answers
- Equalized context → calibra arm gets full transcript + recall

10 new tests (LLMJudgeScorer + methodology). Target post: ~573+ tests.

Cost actual: $XX. Wall-clock: ~NN minutes.
```

---

# Phase 5.9 — RAM efficiency pass — WAVE A

## Problem statement

Earlier runs OOMed (Signal 9) on the 14GB Lenovo. Memory pressure is the recurring blocker for ambitious phases. Phase 5.9 ships the cheap RAM wins:

1. **Lazy-load embedding model** — defer sentence-transformers import until first `recall()` call. Saves ~150-300MB at MCP server startup.
2. **`__slots__` on belief classes** — `Belief`, `Categorical`, `OpenCategorical`, `Triple` get `__slots__`. 30-50% memory savings per Python object.
3. **`CALIBRA_MAX_DRAIN_CONCURRENCY` env var** — default to 1 on low-RAM hosts. Prevents BackgroundDrainer from spawning multiple `claude -p` subprocesses simultaneously.
4. **Lazy-load brain scopes** — don't load global brain if only project queried, vice versa.
5. **Float16 embedding cache** — if beliefs cache embedding vectors, store as `float16` not `float32`.

## Files to modify

| File | Change |
|---|---|
| `brain/core/retrieval.py` | Lazy-load sentence-transformers (move import inside method) |
| `brain/core/belief.py` | Add `__slots__` to Belief class |
| `brain/core/categorical_belief.py` | Add `__slots__` |
| `brain/core/open_categorical.py` | Add `__slots__` |
| `brain/core/triple.py` | Add `__slots__` |
| `brain/mcp/extraction_queue.py` | Honor `CALIBRA_MAX_DRAIN_CONCURRENCY` env, default 1 |
| `brain/mcp/persistence.py` | Lazy-load scopes — don't load global if only project requested |
| `brain/core/retrieval.py` | If embedding cache exists, store as float16 |
| `brain/tests/test_ram_efficiency.py` | NEW — 8 tests |

## Tests for 5.9 (8 tests, target +8)

1. `test_retrieval_lazy_loads_embedding_model` — assert `_model` is None before first recall
2. `test_belief_uses_slots` — assert `belief.__slots__` exists, `__dict__` does not
3. `test_categorical_belief_uses_slots`
4. `test_open_categorical_belief_uses_slots`
5. `test_triple_uses_slots`
6. `test_drain_concurrency_respects_env_var` — set env to 1, verify only one subprocess spawned
7. `test_lazy_load_scope_global_not_loaded_when_only_project` — instrument to count file reads
8. `test_embedding_cache_stored_float16` — assert `dtype == np.float16`

## Memory regression check

Add to test runner: `pytest brain/tests/ -q --memory-baseline=200MB`. If any test exceeds 200MB resident, fail. (Sanity ceiling — adjust if false positives.)

## Architectural escalations

- If `__slots__` breaks pickling/serialization, document and skip the broken classes. Most Python serialization handles `__slots__` natively (pickle, msgpack); `dataclass` with `slots=True` (3.10+) is preferred if dataclasses are involved.
- If lazy embedding model causes test slowdown >10%, add an opt-in `CALIBRA_PRELOAD_EMBEDDINGS=1` env for test environments.

## Calibra write-back

```
calibra.observe_text("Phase 5.9 RAM efficiency. Lazy-load embedding model
(saved ~XXX MB at startup). __slots__ on Belief/Categorical/OpenCategorical/
Triple (saved ~XX% per object). CALIBRA_MAX_DRAIN_CONCURRENCY default 1.
Lazy scope loading. float16 embedding cache. Total expected RAM reduction
at idle: ~XX%.")
```

## Commit message template

```
Phase 5.9: RAM efficiency pass

Five cheap wins:
1. Lazy-load sentence-transformers (saves ~XXX MB at MCP startup)
2. __slots__ on Belief/Categorical/OpenCategorical/Triple
3. CALIBRA_MAX_DRAIN_CONCURRENCY env (default 1, prevents subprocess explosion)
4. Lazy-load brain scopes (don't load global if only project queried)
5. float16 embedding cache (vs float32)

Net: ~XX% reduction in idle RAM. Critical for 14GB-RAM hosts where parallel
agents previously OOMed.

8 new tests, all assertions on memory layout and lazy-loading behavior.

Reference: Python __slots__ optimization guide.
```

---

# Phase 5.10 — SQLite migration — WAVE B

## Problem statement

Calibra stores beliefs in JSON files (`~/.calibra/global.json`, `<cwd>/.calibra/project.json`). JSON loads everything into RAM at startup. At 1000+ beliefs this is fine; at 50K+ it's a problem; at 1M+ it's catastrophic.

Phase 5.10 migrates the persistence layer to SQLite. Schema lets us load only what's queried. Indexes on `hint`, `scope`, `last_observed_at`. Full backward-compat: old JSON files auto-migrate on first read.

## Architectural decisions

**Schema:**

```sql
CREATE TABLE beliefs (
  belief_id TEXT PRIMARY KEY,           -- format: "<scope>:<hint>"
  scope TEXT NOT NULL,                   -- "global" | "project"
  hint TEXT NOT NULL,
  belief_type TEXT NOT NULL,             -- "Belief" | "Categorical" | "OpenCategorical"
  payload TEXT NOT NULL,                 -- JSON-serialized belief state
  confidence REAL NOT NULL,
  reliability REAL NOT NULL,
  n_confirmed INTEGER DEFAULT 0,
  n_contradicted INTEGER DEFAULT 0,
  n_updates INTEGER DEFAULT 0,
  first_observed_at TIMESTAMP NOT NULL,
  last_observed_at TIMESTAMP NOT NULL,
  embedding BLOB                         -- float16 numpy bytes, optional
);

CREATE INDEX idx_beliefs_scope ON beliefs(scope);
CREATE INDEX idx_beliefs_hint ON beliefs(hint);
CREATE INDEX idx_beliefs_last_observed ON beliefs(last_observed_at);
CREATE INDEX idx_beliefs_confidence ON beliefs(confidence);
```

**Migration:** on first `BeliefStore` read, if `~/.calibra/global.json` exists and `~/.calibra/global.db` doesn't, automatically migrate. Keep `.json` as `.json.backup` for safety.

**Backwards compat:** `BeliefStore` API unchanged externally. All callers (server.py, tools.py, BackgroundDrainer) work without modification.

**Concurrency:** SQLite WAL mode enabled. BackgroundDrainer can write while MCP server reads. Cleaner than the file-locking dance JSON requires.

## Files to modify

| File | Change |
|---|---|
| `brain/mcp/persistence.py` | Refactor — SQLite-backed BeliefStore |
| `brain/mcp/migration.py` | NEW — JSON → SQLite migration |
| `brain/mcp/schema.sql` | NEW — DDL |
| `brain/tests/test_sqlite_persistence.py` | NEW — 12 tests |
| `brain/tests/test_migration.py` | NEW — 6 tests |

## Tests for 5.10 (18 tests, target +18)

**SQLite persistence (12):**
1. `test_store_creates_db_on_init`
2. `test_store_save_and_load_belief`
3. `test_store_save_and_load_categorical`
4. `test_store_save_and_load_open_categorical`
5. `test_store_query_by_scope`
6. `test_store_query_by_hint_substring`
7. `test_store_query_by_confidence_threshold`
8. `test_store_query_by_recency`
9. `test_store_atomic_concurrent_writes` (WAL mode)
10. `test_store_persists_embedding_blob`
11. `test_store_handles_belief_deletion`
12. `test_store_recall_uses_index_not_full_scan`

**Migration (6):**
13. `test_migration_detects_legacy_json`
14. `test_migration_preserves_all_beliefs`
15. `test_migration_preserves_track_records`
16. `test_migration_preserves_confidence_reliability`
17. `test_migration_creates_backup_json`
18. `test_migration_idempotent_no_double_migrate`

## Architectural escalations

- If WAL mode causes issues on the user's filesystem (rare on Linux, common on network mounts), fall back to `journal_mode=DELETE` and document.
- If a belief class adds a new field after migration, the JSON `payload` column allows forward-compat without schema migration. Document this as the upgrade pattern.

## Calibra write-back

```
calibra.observe_text("Phase 5.10 SQLite migration. JSON → SQLite for belief
store. WAL mode for concurrent reads/writes. Auto-migration from
~/.calibra/global.json on first run. payload column is JSON-serialized for
forward-compat with new belief fields. Indexes: scope, hint, last_observed,
confidence. Embedding stored as float16 BLOB.")
```

## Commit message template

```
Phase 5.10: SQLite migration for belief store

Replaces JSON files (~/.calibra/{global,project}.json) with SQLite
(~/.calibra/{global,project}.db). WAL mode for concurrent reads/writes.

Schema: beliefs table with scope/hint/belief_type/payload/confidence/
reliability/track-record columns. Embedding stored as float16 BLOB.
Indexes on scope, hint, last_observed_at, confidence.

Migration: JSON files auto-detected on first BeliefStore read, migrated
to SQLite, original kept as .json.backup. Idempotent.

External API unchanged — all callers work without modification.

18 new tests (12 persistence + 6 migration).
```

---

# Phase 5.11 — Working memory layer — WAVE C

## Problem statement

Calibra today is long-term memory only. Beliefs persist forever, accumulate evidence, consolidate during sleep loops. There's no **working memory** — the bounded short-term store with rapid decay that human cognition uses for active reasoning.

Phase 5.11 ships working memory as a distinct module. ~7±2 items capacity (Miller's number, recent literature like Cowan's "magical mystery four"). Items decay on a half-life of ~10 minutes unless reinforced.

## Architectural decisions

**Schema:**

```python
@dataclass
class WorkingMemoryItem:
    item_id: str            # UUID
    content: str            # the active thought / claim / context
    activation: float       # 0.0-1.0, decays over time
    created_at: datetime
    last_accessed_at: datetime
    related_belief_ids: list[str]  # links to long-term beliefs
    metadata: dict
```

**Capacity rule:** when adding an item that would exceed N (default 7), evict the lowest-activation item. Never evict an item with `activation > 0.9` (recent reinforcement).

**Decay:** `activation *= 0.5 ** (elapsed_minutes / half_life_minutes)`. Default half-life = 10 minutes. Tunable via `CALIBRA_WM_HALF_LIFE_MIN` env.

**Access pattern:**

```python
class WorkingMemory:
    def add(self, content: str, related_belief_ids: list[str] = None) -> str:
        # Returns item_id
        ...
    
    def access(self, item_id: str) -> WorkingMemoryItem | None:
        # Reinforces activation to 1.0, updates last_accessed_at
        ...
    
    def list_active(self, threshold: float = 0.1) -> list[WorkingMemoryItem]:
        # Items above threshold, sorted by activation
        ...
    
    def consolidate_to_long_term(self, item_id: str) -> str:
        # Promote: extract belief from working memory item, write to long-term
        # Returns belief_name created in long-term
        ...
    
    def gc(self) -> int:
        # Remove items below 0.01 activation. Returns count removed.
        ...
```

**Storage:** in-memory dict, no persistence required for v1 (working memory is ephemeral by design). Phase 5.13 sleep loop will add periodic snapshot for crash recovery.

**MCP tool exposure:**
- `working_memory_add(content, related_beliefs)` 
- `working_memory_list()`
- `working_memory_consolidate(item_id)`

## Files to create

| File | Purpose |
|---|---|
| `brain/working_memory/__init__.py` | NEW |
| `brain/working_memory/store.py` | NEW — WorkingMemory class |
| `brain/working_memory/decay.py` | NEW — decay function + GC |
| `brain/mcp/tools.py` | Modified — add 3 working_memory tools |
| `brain/mcp/server.py` | Modified — register tools |
| `brain/tests/test_working_memory.py` | NEW — 10 tests |

## Tests for 5.11 (10 tests, target +10)

1. `test_wm_add_returns_item_id`
2. `test_wm_capacity_eviction_at_n_plus_1`
3. `test_wm_capacity_never_evicts_above_0_9`
4. `test_wm_decay_half_life`
5. `test_wm_access_reinforces_activation`
6. `test_wm_list_active_filters_by_threshold`
7. `test_wm_list_active_sorted_by_activation`
8. `test_wm_consolidate_creates_long_term_belief`
9. `test_wm_gc_removes_below_threshold`
10. `test_wm_mcp_tools_registered`

## Architectural escalations

- Decay computed lazily on access, not on a timer thread. Cheaper. Documented.
- If consolidation fails (long-term store error), keep item in WM and log error. Don't lose data.
- Half-life of 10 min is a starting guess. If user feedback shows items decay too fast/slow, tune. Document the decision.

## Calibra write-back

```
calibra.observe_text("Phase 5.11 working memory layer. ~7 items capacity,
half-life 10 min decay (Miller/Cowan literature). MCP tools:
working_memory_add, list, consolidate. In-memory only for v1 — Phase 5.13
sleep loop adds snapshot persistence.")
```

## Commit message template

```
Phase 5.11: working memory layer

Bounded short-term store with rapid decay. ~7 items capacity (Miller 1956,
refined by Cowan 2001 to 4 ± 1). Half-life 10 min default, tunable via
CALIBRA_WM_HALF_LIFE_MIN.

API: add, access, list_active, consolidate_to_long_term, gc.
MCP tools: working_memory_add, working_memory_list, working_memory_consolidate.

In-memory only for v1. Phase 5.13 sleep loop will add snapshot persistence.

10 new tests.

Citations:
- Miller GA (1956). The magical number seven, plus or minus two.
- Cowan N (2001). The magical mystery four: How is working memory capacity limited?
```

---

# Phase 5.12 — Episodic memory consolidation — WAVE C

## Problem statement

Phase 5.7 shipped semantic consolidation (merge similar beliefs). Phase 5.12 adds **episodic** consolidation — sequences of related observations bundled into a memorable "episode" that can be replayed later.

When the brain has been quiet for N minutes, the consolidation thread:
1. Identifies temporally-clustered observations (same scope, within ~30 min window)
2. Bundles them into an `Episode` with summary, time range, related beliefs
3. Stores episodes for future replay (Phase 5.13 sleep loop)

This is the foundation for hippocampal-replay-style memory architecture.

## Architectural decisions

**Schema (extends Phase 5.10 SQLite):**

```sql
CREATE TABLE episodes (
  episode_id TEXT PRIMARY KEY,           -- UUID
  scope TEXT NOT NULL,
  summary TEXT NOT NULL,                 -- LLM-generated 1-2 sentence summary
  start_at TIMESTAMP NOT NULL,
  end_at TIMESTAMP NOT NULL,
  observation_count INTEGER NOT NULL,
  related_belief_ids TEXT NOT NULL,      -- JSON array
  raw_observations TEXT NOT NULL,        -- JSON array of source texts
  metadata TEXT
);

CREATE INDEX idx_episodes_scope ON episodes(scope);
CREATE INDEX idx_episodes_start ON episodes(start_at);
```

**Consolidation algorithm:**

```python
def consolidate_episodes(scope: str, min_window_min: float = 5.0,
                        max_window_min: float = 30.0) -> ConsolidationReport:
    """
    1. Fetch all observations from event log (last 24 hours)
    2. Cluster by temporal proximity:
       - Two observations within `min_window_min` → same episode
       - Two observations more than `max_window_min` apart → different episodes
       - In between: link if related (shared entities)
    3. For each cluster of size > 2:
       - Generate summary via Haiku 4.5
       - Compute related_belief_ids from observations
       - Insert into episodes table
    4. Return ConsolidationReport
    """
```

**Trigger:** runs every 30 minutes via BackgroundDrainer thread (configurable via `CALIBRA_EPISODE_INTERVAL_MIN`).

**MCP tool exposure:**
- `episodes_list(since, limit)`
- `episodes_recall(query)` — semantic search over episode summaries

## Files to create

| File | Purpose |
|---|---|
| `brain/episodic/__init__.py` | NEW |
| `brain/episodic/episode.py` | NEW — Episode dataclass + storage |
| `brain/episodic/consolidator.py` | NEW — temporal clustering + summary generation |
| `brain/episodic/schema.sql` | NEW — DDL |
| `brain/mcp/tools.py` | Modified — add 2 episode tools |
| `brain/mcp/server.py` | Modified — schedule consolidator thread |
| `brain/tests/test_episodic_consolidator.py` | NEW — 8 tests |

## Tests for 5.12 (8 tests, target +8)

1. `test_episode_creates_schema`
2. `test_consolidator_clusters_temporal_proximity`
3. `test_consolidator_separates_distant_observations`
4. `test_consolidator_links_related_observations_in_window`
5. `test_consolidator_generates_summary_via_llm`
6. `test_consolidator_records_related_beliefs`
7. `test_episodes_recall_semantic_search`
8. `test_consolidator_idempotent_on_double_run`

## Architectural escalations

- Summary generation costs 1 Haiku call per episode. Budget is small but real. Use a daily cap (`CALIBRA_EPISODE_SUMMARY_DAILY_CAP`, default 100).
- If observations don't have explicit timestamps in event log, use `enqueued_at` from the queue.
- If two episodes overlap in time (rare with the clustering algorithm but possible), keep both. Don't try to merge — they may represent genuinely different topical threads.

## Calibra write-back

```
calibra.observe_text("Phase 5.12 episodic memory. Temporal clustering of
observations into episodes. LLM-summarized via Haiku 4.5. Stored in
episodes table (extends 5.10 SQLite). Runs every 30 min via BackgroundDrainer.
Foundation for Phase 5.13 sleep/replay loop. Citations: Diekelmann & Born
2010 (sleep consolidation), Buzsáki 2015 (hippocampal replay).")
```

## Commit message template

```
Phase 5.12: episodic memory consolidation

Temporal clustering of observations into episodes. Foundation for
hippocampal-replay-style memory architecture (Phase 5.13).

Algorithm: cluster observations within 5-30 min temporal windows, link
those sharing entities, generate LLM summary, store in episodes table.

Runs every 30 min via BackgroundDrainer thread.
MCP tools: episodes_list, episodes_recall (semantic search).

8 new tests.

Citations:
- Diekelmann S, Born J (2010). The memory function of sleep. Nat Rev Neurosci.
- Buzsáki G (2015). Hippocampal sharp wave-ripple. Hippocampus.
```

---

# Final reviewer phase

After all 5 commits land:

1. Verify all commits pushed: `git log --oneline origin/active-inference -10`
2. Verify test count: `pytest brain/tests/ omnix/tests/ -q | tail -3` shows ≥ 640
3. Verify no co-author trailers across all 5 new commits
4. Read each phase's commit message and any partial reports
5. Query Calibra for accumulated lessons:
   ```
   calibra.recall(query="Path A vindicate harden lessons")
   calibra.recall(query="working memory consolidation architecture")
   calibra.list_beliefs(scope="global")
   ```
6. Run Calibra smoke test end-to-end:
   ```bash
   # Verify MCP server starts cleanly with new SQLite store
   CALIBRA_DRAIN_DISABLED=1 python -c "
   from brain.mcp.tools import CalibraTools
   t = CalibraTools()
   print(t.recall('hello'))
   print(t.list_beliefs(scope='global')[:3])
   "
   ```
7. Produce final report at `~/brain-experiments/REPORT_PATH_A_<date>.md`

---

# Cross-phase pre-flight summary

```
Wave A (parallel):
  Phase 6.5  — benchmarks/locomo/ → +10 tests, LoCoMo F1 result documented
  Phase 5.9  — brain/core/ + brain/mcp/ → +8 tests
  After both: 581 tests + LoCoMo report

Wave B (sequential):
  Phase 5.10 — brain/mcp/persistence.py refactor → +18 tests
  After: 599 tests, SQLite-backed Calibra

Wave C (parallel):
  Phase 5.11 — brain/working_memory/ NEW → +10 tests
  Phase 5.12 — brain/episodic/ NEW → +8 tests
  After both: 617 tests

Final reviewer: read-only summary
```

Net: 563 → 617+ tests across 5 commits + LoCoMo redo report.

---

# Launch command (paste into Cursor agent panel at ~/brain-experiments)

Open Cursor at `~/brain-experiments`, `Ctrl+I` for agent panel, switch to Agent mode, pick Opus 4.7, paste:

```
/godmode-engineer-prompter

Path A spec is at PATH_A_VINDICATE_HARDEN_SPEC.md. Read it and execute all 5
phases per the three-wave orchestration shape using ruflo's swarm + agent
tools.

WAVE A: spawn phase_6_5_locomo_redo and phase_5_9_ram_efficiency in PARALLEL
via ruflo agent_spawn. File footprints disjoint: 6.5 owns benchmarks/locomo/,
5.9 owns brain/core/ + brain/mcp/. Wait for both to commit and push. Then
write Wave A lessons to Calibra via observe_text.

WAVE B: phase_5_10_sqlite_migration runs SEQUENTIALLY from this lead session.
Touches persistence.py which is imported everywhere — must not parallelize
with anything. Run full pytest suite after to verify no regressions. Write
to Calibra.

WAVE C: spawn phase_5_11_working_memory and phase_5_12_episodic_consol in
PARALLEL. Both are NEW modules in disjoint directories. Wait for both, write
Wave C lessons to Calibra.

FINAL: reviewer agent runs read-only across all 5 commits. Queries
calibra.recall for accumulated lessons. Generates REPORT_PATH_A_<date>.md.

SKILLS ACTIVE: invoke /godmode-engineer-prompter at the start of every
phase. Each phase agent's first message must include this invocation.

Full autonomy authorized. Make decisions and ship results. Don't wait for Hg.

RESEARCH AUTHORITY: web-search 2025-2026 papers/docs/repos when stuck >2
attempts. Time-box at 30 min per stuck point. Cite in commit messages. Do
NOT change Calibra's architecture based on a paper — papers can fix bugs,
swap algorithms, refine heuristics. Cannot make Calibra into something
other than what MASTER_ROADMAP describes.

CALIBRA SELF-LEARNING AUTHORITY: every phase opens with calibra.recall to
check for prior lessons; closes with calibra.observe_text to write back
decisions, citations, surprises. The reviewer queries the accumulated brain.

Hard-stop reserved ONLY for things that would: invalidate prior phases
(5.1b through 7.0), delete existing tests, or fundamentally change
Calibra's architecture. Everything else: decide and ship.

If a phase is genuinely impossible as specified, ship phase_X.partial,
document deferred, move to next phase. Don't halt the whole run.

CRITICAL: NEVER add Co-Authored-By trailers to commits. CLAUDE.md project
rule. Strip any trailer that tries to sneak in. Verify after every commit:
  git log -1 --pretty=full | grep -i "co-author" || echo "OK no trailer"

Push after each phase commits. Don't accumulate locally.

If a Wave A or C spawned sub-agent loses tool permissions or dies silently
(the 4c.1b/4c.2 Ruflo failure mode), fall back IMMEDIATELY to executing
that phase from this lead session. Don't waste time reviving dead sub-agents.

If calibra MCP disconnects, attempt reconnect via Cursor's MCP panel. If
reconnect fails, document and proceed without self-learning — don't halt.

MEMORY MITIGATION: 14GB RAM machine. Wave A and C are parallel-2-only, NOT
parallel-N. Wave B is single-agent sequential. Don't run pytest concurrently
with thinking-heavy operations.

BUDGET: Phase 6.5 needs ≥$30 in Anthropic Max overage credits. Verify
before starting that phase. If budget unavailable, ship phase_6.5.partial
with sample of 50-Q and document.

Produce a final report when all 5 phases complete or when you stop.

Begin with Wave A.
```

---

# Ship it

```bash
cp ~/Downloads/PATH_A_VINDICATE_HARDEN_SPEC.md ~/brain-experiments/
```

Open Cursor, paste launch command. The agent will invoke `/godmode-engineer-prompter` and call ruflo's `swarm_init` + `agent_spawn` MCP tools to launch Wave A in parallel.
