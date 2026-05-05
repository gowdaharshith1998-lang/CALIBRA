# Path B — Calibra Layer 2 Brain Architecture Spec

**Phases:** 5.11 working memory · 5.12 episodic memory · 5.13 sleep/replay loop · 5.14 Hopfield associative recall · 5.15 curiosity engine

**Goal:** Ship the brain-inspired memory dynamics that take Calibra from "calibrated belief store" to "memory architecture with working/episodic/replay/associative-recall/curiosity primitives."

**Branch:** `active-inference`
**Baseline:** 555 brain tests + 8 omnix tests = 563 passing
**Target:** ~620+ tests across 5 commits, all pushed
**Estimated wall-clock:** 10-16 hours of orchestrated execution
**IDE:** Cursor 3.0 with Ruflo + Calibra MCPs connected
**Skills active:** `/godmode-engineer-prompter` invoked at start of every phase
**Co-author trailer rule:** NEVER add. Verify after every commit.

---

## Orchestration shape — three waves

```
WAVE A (parallel, 2 agents, ZERO file overlap)
├── phase_5_11_working_memory     → brain/working_memory/ (NEW)
└── phase_5_12_episodic_memory    → brain/episodic/ (NEW)

  ↓ both commits pushed, lessons written to calibra

WAVE B (sequential, 1 agent, requires Wave A schemas)
└── phase_5_13_sleep_replay_loop  → brain/sleep/ (NEW), uses 5.11 + 5.12

  ↓ commit pushed, lessons written

WAVE C (parallel, 2 agents, ZERO file overlap)
├── phase_5_14_hopfield_recall    → brain/associative/ (NEW)
└── phase_5_15_curiosity_engine   → brain/curiosity/ (NEW)

  ↓ both commits pushed

FINAL
└── reviewer  → read-only summary, queries calibra
```

**Why these waves:**

- **5.11 + 5.12 parallel:** working memory and episodic memory are both NEW modules in disjoint directories. Both add MCP tools to `tools.py` and `server.py` — those edits CAN merge as long as agents add to different sections. Coordinate by claiming line ranges in commit messages.
- **5.13 sequential:** sleep/replay loop integrates working memory + episodic memory + long-term store. Touches multiple modules. Must run after Wave A.
- **5.14 + 5.15 parallel:** Hopfield and curiosity are NEW modules in disjoint directories. Both reference long-term store but don't modify it.

**Parallelism savings:** ~3-4 hours.

**Failure mode protection:** if a Wave A or C spawned sub-agent dies silently, lead falls back to executing from its own session.

---

## Hard rules

Same as standard. NEVER add Co-Authored-By trailers, no regressions, push after commit, `CALIBRA_DRAIN_DISABLED=1` for tests, pre-flight, calibra recall+observe at phase boundaries, research authority active, ship `phase_X.partial` if impossible, invoke `/godmode-engineer-prompter` at start of every phase.

---

# Phase 5.11 — Working memory layer — WAVE A

## Problem statement

Calibra today is long-term memory only. No bounded short-term store, no rapid decay, no active reasoning context. Phase 5.11 ships working memory.

## Architectural decisions

**Capacity:** ~7±2 items (Miller 1956), refined by Cowan (2001) to 4 ± 1. Default N=7, tunable via `CALIBRA_WM_CAPACITY`.

**Decay:** `activation *= 0.5 ** (elapsed_minutes / half_life_minutes)`. Half-life default 10 min, tunable.

**Eviction:** when adding an item that would exceed capacity, evict the lowest-activation item. NEVER evict items above 0.9 (recent reinforcement protection).

**Schema:**

```python
@dataclass
class WorkingMemoryItem:
    item_id: str
    content: str
    activation: float
    created_at: datetime
    last_accessed_at: datetime
    related_belief_ids: list[str]
    metadata: dict
```

**Storage:** in-memory dict. v1 doesn't persist (working memory is ephemeral by design). Phase 5.13 sleep loop adds snapshot for crash recovery.

**MCP tools:** `working_memory_add`, `working_memory_list`, `working_memory_consolidate`.

## Files

| File | Change |
|---|---|
| `brain/working_memory/__init__.py` | NEW |
| `brain/working_memory/store.py` | NEW — WorkingMemory class |
| `brain/working_memory/decay.py` | NEW — decay function + GC |
| `brain/mcp/tools.py` | Modified — add 3 tools |
| `brain/mcp/server.py` | Modified — register tools |
| `brain/tests/test_working_memory.py` | NEW — 10 tests |

## Tests (10, target +10)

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

## Calibra write-back

```
calibra.observe_text("Phase 5.11 working memory. ~7 capacity, half-life 10
min. MCP tools: add, list, consolidate. In-memory v1. Citations: Miller 1956,
Cowan 2001.")
```

## Commit message

```
Phase 5.11: working memory layer

Bounded short-term store. ~7 items capacity (Miller 1956, refined by Cowan
2001). Half-life 10 min decay. Eviction protects items above 0.9 activation.

API: add, access, list_active, consolidate_to_long_term, gc.
MCP tools: working_memory_add, list, consolidate.

10 new tests. Target post: 573+ tests.

Citations:
- Miller GA (1956). The magical number seven, plus or minus two.
- Cowan N (2001). The magical mystery four.
```

---

# Phase 5.12 — Episodic memory consolidation — WAVE A

## Problem statement

Phase 5.7 shipped semantic consolidation (merge similar beliefs). Phase 5.12 adds episodic — temporal sequences of related observations bundled into memorable "episodes" that can be replayed by Phase 5.13.

## Architectural decisions

**Schema (extends SQLite if Phase 5.10 has shipped, otherwise standalone JSON):**

```sql
CREATE TABLE episodes (
  episode_id TEXT PRIMARY KEY,
  scope TEXT NOT NULL,
  summary TEXT NOT NULL,                 -- LLM-generated
  start_at TIMESTAMP NOT NULL,
  end_at TIMESTAMP NOT NULL,
  observation_count INTEGER NOT NULL,
  related_belief_ids TEXT NOT NULL,      -- JSON array
  raw_observations TEXT NOT NULL,        -- JSON array of source texts
  metadata TEXT
);
```

**Algorithm:** cluster observations within 5-30 min temporal windows, link those sharing entities, generate Haiku 4.5 summary, store.

**Trigger:** every 30 min via BackgroundDrainer (configurable via `CALIBRA_EPISODE_INTERVAL_MIN`).

**MCP tools:** `episodes_list`, `episodes_recall` (semantic search over summaries).

## Files

| File | Change |
|---|---|
| `brain/episodic/__init__.py` | NEW |
| `brain/episodic/episode.py` | NEW — Episode dataclass |
| `brain/episodic/consolidator.py` | NEW — clustering + summary |
| `brain/episodic/schema.sql` | NEW — DDL |
| `brain/mcp/tools.py` | Modified — add 2 tools |
| `brain/mcp/server.py` | Modified — schedule consolidator |
| `brain/tests/test_episodic.py` | NEW — 8 tests |

## Tests (8, target +8)

1. `test_episode_creates_schema`
2. `test_consolidator_clusters_temporal_proximity`
3. `test_consolidator_separates_distant_observations`
4. `test_consolidator_links_related_observations`
5. `test_consolidator_generates_summary_via_llm`
6. `test_consolidator_records_related_beliefs`
7. `test_episodes_recall_semantic_search`
8. `test_consolidator_idempotent_on_double_run`

## Architectural escalations

- Summary generation = 1 Haiku call per episode. Daily cap via `CALIBRA_EPISODE_SUMMARY_DAILY_CAP` (default 100).
- Use `enqueued_at` from queue if observations lack timestamps.

## Calibra write-back

```
calibra.observe_text("Phase 5.12 episodic. Temporal clustering 5-30 min,
LLM summary, runs every 30 min via BackgroundDrainer. Foundation for 5.13
sleep/replay. Citations: Diekelmann & Born 2010, Buzsáki 2015.")
```

## Commit message

```
Phase 5.12: episodic memory consolidation

Temporal clustering of observations into episodes. Foundation for
hippocampal-replay-style architecture (Phase 5.13).

Algorithm: cluster within 5-30 min windows, link via shared entities,
LLM-summarize via Haiku 4.5. Runs every 30 min via BackgroundDrainer.

MCP tools: episodes_list, episodes_recall (semantic search).

8 new tests.

Citations:
- Diekelmann S, Born J (2010). The memory function of sleep.
- Buzsáki G (2015). Hippocampal sharp wave-ripple.
```

---

# Phase 5.13 — Sleep/replay loop — WAVE B

## Problem statement

Phase 5.7 (semantic consolidation) and 5.12 (episodic clustering) are isolated. Phase 5.13 unifies them into a sleep/replay loop that runs when Calibra has been idle for N minutes:

1. Detect idle (no `observe_text` calls for `CALIBRA_IDLE_THRESHOLD_MIN`, default 5)
2. Replay recent episodes back through the brain
3. Update reliability counters based on replay-confirmed beliefs
4. Trigger semantic consolidation (Phase 5.7)
5. Generate dream-like creative associations between distant beliefs (Phase 5.14 substrate)
6. Sleep until next idle period

This is the architectural substrate for hippocampal-replay-inspired learning. The brain learns more from idle replay than from initial observation, mirroring biological sleep consolidation.

## Architectural decisions

**Idle detection:** track `last_observation_at` timestamp. If `now - last_observation_at > CALIBRA_IDLE_THRESHOLD_MIN`, sleep loop activates.

**Replay algorithm:**
```python
def sleep_replay_cycle(scope: str, episode_count: int = 10) -> ReplayReport:
    """
    1. Fetch most recent N episodes from episodic store (Phase 5.12).
    2. For each episode:
       a. Iterate raw_observations
       b. For each, call calibra.recall(observation) on long-term brain
       c. If recall returns matching belief: increment n_confirmed (replay-reinforced)
       d. If recall returns contradicting belief: log to ContradictionQueue for review
    3. Run semantic consolidation (Phase 5.7) on the recently-replayed beliefs
    4. Snapshot working memory state to disk (crash recovery for next session)
    5. Return ReplayReport with stats
    """
```

**Snapshot persistence:** save working memory state to `~/.calibra/wm_snapshot.json`. On next session start, restore. Idempotent.

**Schedule:** runs in BackgroundDrainer thread. Yields to user observations immediately if `observe_text` is called during sleep.

**MCP tools:**
- `sleep_status()` — is the brain currently sleeping/awake, last replay stats
- `sleep_force_replay()` — manually trigger a replay cycle (for testing/research)

## Files

| File | Change |
|---|---|
| `brain/sleep/__init__.py` | NEW |
| `brain/sleep/replay.py` | NEW — replay algorithm |
| `brain/sleep/snapshot.py` | NEW — WM persistence |
| `brain/sleep/idle_detector.py` | NEW — idle tracking |
| `brain/mcp/tools.py` | Modified — add 2 tools |
| `brain/mcp/server.py` | Modified — schedule sleep loop in BackgroundDrainer |
| `brain/mcp/extraction_queue.py` | Modified — track last_observation_at |
| `brain/tests/test_sleep_replay.py` | NEW — 10 tests |

## Tests (10, target +10)

1. `test_idle_detector_threshold`
2. `test_replay_iterates_recent_episodes`
3. `test_replay_increments_n_confirmed_on_match`
4. `test_replay_logs_contradictions`
5. `test_replay_triggers_consolidation`
6. `test_snapshot_saves_wm_state`
7. `test_snapshot_restores_wm_state_on_restart`
8. `test_snapshot_idempotent`
9. `test_sleep_yields_to_observation_immediately`
10. `test_sleep_force_replay_mcp_tool`

## Architectural escalations

- Replay is computationally heavy. Cap at N=10 episodes per cycle to prevent runaway.
- Contradictions during replay should NOT auto-update beliefs (replay is not new evidence). Log them to a ContradictionQueue for human/agent review later.
- If a sleep cycle triggers during high system load (CPU > 80%, RAM > 90%), defer for 5 min and try again.

## Calibra write-back

```
calibra.observe_text("Phase 5.13 sleep/replay loop. Idle detection >5 min
triggers replay of last 10 episodes. n_confirmed reinforced on recall match,
contradictions logged. Triggers Phase 5.7 consolidation. WM snapshot to
~/.calibra/wm_snapshot.json. Yields to observations immediately. Citations:
Diekelmann & Born 2010, Buzsáki 2015, McNaughton sharp wave-ripple work.")
```

## Commit message

```
Phase 5.13: sleep/replay loop

Hippocampal-replay-inspired sleep architecture. Idle detection >5 min
triggers replay of last 10 episodes through the long-term brain. Replay
matches reinforce n_confirmed; contradictions log to ContradictionQueue
without auto-updating beliefs (replay isn't new evidence).

Triggers Phase 5.7 semantic consolidation on replayed beliefs.

WM snapshot to disk on each cycle for crash recovery.

Yields to user observations immediately — non-blocking.

10 new tests. Target post: 591+ tests.

Citations:
- Diekelmann S, Born J (2010). The memory function of sleep.
- Buzsáki G (2015). Hippocampal sharp wave-ripple.
- McNaughton BL et al. (1996). Deciphering the hippocampal polyglot.
```

---

# Phase 5.14 — Hopfield associative recall — WAVE C

## Problem statement

Calibra's recall today is similarity-based (cosine over embeddings). That's retrieval. Hopfield-style associative recall is **pattern completion** from partial cues — give the brain a fragment and it completes the full pattern through energy minimization dynamics.

Phase 5.14 adds modern continuous Hopfield network (Ramsauer et al. 2020, "Hopfield Networks is All You Need") on top of Calibra's existing belief embeddings. This is genuinely different from cosine similarity — it can recover beliefs from highly partial/noisy queries that cosine misses.

## Architectural decisions

**Modern Hopfield update:**
```
ξ_new = X * softmax(β * X^T * ξ)
```
Where `X` is the matrix of stored belief embeddings, `ξ` is the query, `β` is inverse temperature. High β → exact retrieval; low β → metastable mixed states.

**Storage:** reuses existing belief embeddings. No new storage layer.

**API:**
```python
class HopfieldRecaller:
    def __init__(self, beliefs: list[Belief], beta: float = 8.0):
        ...
    
    def recall(self, query: str, max_iterations: int = 5) -> list[BeliefMatch]:
        """
        Pattern completion from query. Returns matches ranked by stability
        (how strongly the energy basin attracts the query state).
        """
        ...
    
    def energy(self, state: np.ndarray) -> float:
        """Compute energy of a query state for diagnostic purposes."""
        ...
```

**MCP tool:** `recall_associative(query, beta)` — alternate to standard `recall()` for partial-cue retrieval.

## Files

| File | Change |
|---|---|
| `brain/associative/__init__.py` | NEW |
| `brain/associative/hopfield.py` | NEW — modern continuous Hopfield |
| `brain/mcp/tools.py` | Modified — add `recall_associative` tool |
| `brain/mcp/server.py` | Modified — register tool |
| `brain/tests/test_hopfield.py` | NEW — 10 tests |

## Tests (10, target +10)

1. `test_hopfield_pattern_completion_clean_query`
2. `test_hopfield_pattern_completion_noisy_query`
3. `test_hopfield_pattern_completion_partial_query`
4. `test_hopfield_high_beta_exact_retrieval`
5. `test_hopfield_low_beta_metastable_mixed`
6. `test_hopfield_energy_decreases_with_iterations`
7. `test_hopfield_handles_empty_belief_set`
8. `test_hopfield_recovers_from_distractor_storage`
9. `test_hopfield_mcp_tool_registered`
10. `test_hopfield_complementary_to_cosine_recall` — find a case where Hopfield retrieves a belief cosine misses

## Architectural escalations

- Hopfield computation is O(N) per recall over N stored beliefs. At 1M beliefs this is slow. Document threshold; cap at N=10K for v1 (sample if more).
- β tuning is empirical. Default β=8 from Ramsauer paper. Expose as parameter for users to tune.

## Calibra write-back

```
calibra.observe_text("Phase 5.14 Hopfield associative recall. Modern continuous
Hopfield (Ramsauer et al. 2020, 'Hopfield Networks is All You Need'). Pattern
completion from partial/noisy queries. β=8 default. Complements cosine recall.
MCP tool: recall_associative.")
```

## Commit message

```
Phase 5.14: Hopfield associative recall (pattern completion)

Modern continuous Hopfield network (Ramsauer et al. 2020) on top of existing
belief embeddings. Update rule: ξ_new = X * softmax(β * X^T * ξ).

Pattern completion from partial/noisy queries — finds beliefs that cosine
similarity misses. High β → exact retrieval; low β → metastable mixed states.

MCP tool: recall_associative(query, beta=8.0).

10 new tests including "Hopfield retrieves belief cosine misses" demonstration.

Citation: Ramsauer H et al. (2020). Hopfield Networks is All You Need.
ICLR 2021. arXiv:2008.02217.
```

---

# Phase 5.15 — Curiosity engine — WAVE C

## Problem statement

Calibra today is reactive: agents tell it things, it stores. Phase 5.15 makes Calibra **proactively curious** — when the brain detects high uncertainty around a topic that's been recurrently observed, it generates a query the agent (or user) should answer next.

This is Expected Information Gain (EIG) maximization, the active-inference principle Karl Friston has spent his career formalizing. Calibra computes: "if I knew the answer to question Q, how much would my belief uncertainty drop?" The brain ranks unknowns by EIG and surfaces top-K to the agent.

This is the substrate for self-directed exploration. The brain knows what it doesn't know and asks for it.

## Architectural decisions

**EIG computation:**
```
EIG(Q) = H(belief) - E[H(belief | answer to Q)]
```
Where H is entropy. For Calibra's Categorical/OpenCategorical beliefs, this is computable directly from α counts.

**Curiosity scan:** runs every N hours (default 6) via BackgroundDrainer:
1. Identify beliefs with `confidence < 0.5` AND `n_updates > 3` (uncertain but recurrent)
2. For each, compute EIG of asking a clarifying question
3. Rank by EIG, store top-K (default 10) in `curiosity_queue`
4. Surface via MCP tool

**Schema:**

```sql
CREATE TABLE curiosity_questions (
  question_id TEXT PRIMARY KEY,
  question_text TEXT NOT NULL,           -- LLM-generated natural language
  related_belief_id TEXT NOT NULL,
  expected_information_gain REAL NOT NULL,
  generated_at TIMESTAMP NOT NULL,
  status TEXT DEFAULT 'pending',          -- pending | asked | answered | dismissed
  asked_at TIMESTAMP,
  answered_at TIMESTAMP,
  answer TEXT
);

CREATE INDEX idx_curiosity_status ON curiosity_questions(status);
CREATE INDEX idx_curiosity_eig ON curiosity_questions(expected_information_gain);
```

**Question generation:** LLM (Haiku) takes the belief + uncertainty state, generates a natural language question. "I'm uncertain whether Hg works at OpenAI or Anthropic. Which is it?"

**MCP tools:**
- `curiosity_top_k(k)` — return top-K curiosity questions by EIG
- `curiosity_answer(question_id, answer)` — provide answer, brain absorbs it as observation

## Files

| File | Change |
|---|---|
| `brain/curiosity/__init__.py` | NEW |
| `brain/curiosity/eig.py` | NEW — EIG computation for Categorical/OpenCategorical |
| `brain/curiosity/question_generator.py` | NEW — LLM question generation |
| `brain/curiosity/scanner.py` | NEW — periodic scan algorithm |
| `brain/curiosity/schema.sql` | NEW — DDL |
| `brain/mcp/tools.py` | Modified — add 2 curiosity tools |
| `brain/mcp/server.py` | Modified — schedule scanner |
| `brain/tests/test_curiosity.py` | NEW — 10 tests |

## Tests (10, target +10)

1. `test_eig_computation_categorical`
2. `test_eig_computation_open_categorical`
3. `test_eig_higher_for_more_uncertain_beliefs`
4. `test_scanner_identifies_uncertain_recurrent_beliefs`
5. `test_scanner_ranks_by_eig`
6. `test_question_generator_produces_natural_language`
7. `test_curiosity_top_k_returns_pending_only`
8. `test_curiosity_answer_creates_observation`
9. `test_curiosity_answer_updates_status`
10. `test_curiosity_idempotent_no_duplicate_questions`

## Architectural escalations

- EIG over OpenCategorical (unbounded categories) is approximate. Use the Phase 4f decay-rate-aware approximation. Document.
- Question generation costs 1 Haiku call per question. Daily cap (`CALIBRA_CURIOSITY_DAILY_CAP`, default 50).
- "Uncertain but recurrent" thresholds (confidence < 0.5, n_updates > 3) are starting guesses. Tune empirically.

## Calibra write-back

```
calibra.observe_text("Phase 5.15 curiosity engine. EIG maximization (Friston
active inference). Identifies uncertain+recurrent beliefs, generates natural-
language questions, ranks by expected information gain. MCP tools:
curiosity_top_k, curiosity_answer. Scanner runs every 6 hours.
Substrate for self-directed exploration.")
```

## Commit message

```
Phase 5.15: curiosity engine — Expected Information Gain maximization

Calibra becomes proactively curious. Periodic scan (every 6h) identifies
uncertain+recurrent beliefs, computes EIG of clarifying questions, ranks
by EIG, surfaces top-K via MCP.

EIG = H(belief) - E[H(belief | answer)] computed directly from α counts
for Categorical/OpenCategorical beliefs.

Question generation via Haiku 4.5. "I'm uncertain whether X or Y. Which?"

MCP tools: curiosity_top_k(k), curiosity_answer(question_id, answer).

The brain knows what it doesn't know and asks for it. Substrate for
self-directed exploration.

10 new tests.

Citation: Friston K (2010). The free-energy principle: a unified brain
theory? Nat Rev Neurosci 11, 127-138.
```

---

# Final reviewer phase

After all 5 commits land:

1. Verify all commits pushed
2. Verify test count: ≥ 620
3. Verify no co-author trailers
4. Run end-to-end smoke:
   ```bash
   CALIBRA_DRAIN_DISABLED=1 python -c "
   from brain.mcp.tools import CalibraTools
   t = CalibraTools()
   # Test working memory
   t.working_memory_add('test thought', [])
   print('WM:', t.working_memory_list())
   # Test associative recall
   t.observe_text('Hg is testing the brain architecture.')
   print('Hopfield:', t.recall_associative('testing brain'))
   # Test curiosity
   print('Curiosity:', t.curiosity_top_k(5))
   "
   ```
5. Query Calibra for accumulated lessons:
   ```
   calibra.recall(query="Path B layer 2 architecture lessons")
   calibra.recall(query="hippocampal replay sleep consolidation")
   ```
6. Produce final report at `~/brain-experiments/REPORT_PATH_B_<date>.md`

---

# Cross-phase summary

```
Wave A (parallel):
  Phase 5.11 working memory   → +10 tests
  Phase 5.12 episodic memory  → +8 tests
  After both: 581 tests

Wave B (sequential):
  Phase 5.13 sleep/replay     → +10 tests
  After: 591 tests

Wave C (parallel):
  Phase 5.14 Hopfield recall  → +10 tests
  Phase 5.15 curiosity engine → +10 tests
  After both: 611 tests

Net: 563 → 611+ tests across 5 commits.
```

---

# Launch command

```
/godmode-engineer-prompter

Path B Layer 2 brain architecture spec is at PATH_B_LAYER_2_BRAIN_SPEC.md.
Read it and execute all 5 phases per the three-wave orchestration shape
using ruflo's swarm + agent_spawn tools.

WAVE A: spawn phase_5_11_working_memory and phase_5_12_episodic_memory in
PARALLEL. File footprints: 5.11 owns brain/working_memory/, 5.12 owns
brain/episodic/. Both add MCP tools to tools.py and server.py — coordinate
via different sections (5.11 adds to "working memory tools" section, 5.12
to "episodic tools" section). Wait for both. Write to Calibra.

WAVE B: phase_5_13_sleep_replay_loop runs SEQUENTIALLY from this lead session.
Touches multiple modules. Cannot parallelize. Run full pytest after.

WAVE C: spawn phase_5_14_hopfield_recall and phase_5_15_curiosity_engine in
PARALLEL. Disjoint NEW directories. Wait for both, write to Calibra.

FINAL: reviewer agent runs read-only, queries calibra, generates
REPORT_PATH_B_<date>.md.

SKILLS ACTIVE: invoke /godmode-engineer-prompter at start of every phase.

[STANDARD AUTONOMY + RESEARCH AUTHORITY + CALIBRA SELF-LEARNING + HARD-STOP +
PARTIAL-SHIPPING + NO-CO-AUTHOR-TRAILERS + PUSH-AFTER-COMMIT + WAVE-A/C-FALLBACK +
MCP-RECONNECT + MEMORY-MITIGATION rules apply, identical to Path A spec.]

Begin with Wave A.
```

---

# Ship it

```bash
cp ~/Downloads/PATH_B_LAYER_2_BRAIN_SPEC.md ~/brain-experiments/
```

Open Cursor, paste launch command.
