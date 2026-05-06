# Overnight Automated Build — 5 Phases + Phase 6.5 Calibra Arm Resume

**Date:** 2026-05-06 (overnight)
**Anchor commit:** `05940a8` — clean baseline. THIS IS THE REVERT POINT.
**Branch:** `active-inference`
**Test floor:** 738 (verified at anchor)
**Budget:** $0 — all phases pure code, no LLM calls except Phase 6.5 resume
**IDE:** Cursor 3.0 with Ruflo + Calibra MCPs connected
**Skill:** `/godmode-engineer-prompter` invoked at start of every phase, `/godmode` for implementation

---

## Why this exists, recorded honestly

Hg explicitly chose this scope at 3 AM after 17 hours awake, with full information that:

1. Three of the five build phases (5.28, affect, workspace) had no spec on disk
2. The OMNIX mistake from the same session morning was the same pattern
3. Architecture decisions for the unspec'd phases would be made by Claude with default choices documented in-line, not pre-reviewed by Hg

This file proceeds with that override. Damage controls below are non-negotiable.

---

## Hard auto-rollback rule (NON-NEGOTIABLE — applies to every phase)

After each phase commits, the agent runs:

```bash
CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q 2>&1 | tail -3
```

If passing test count is `< 738` at any boundary:
1. `git reset --hard HEAD~1` immediately (rolls back the just-committed phase)
2. Mark this phase and all subsequent phases as `BLOCKED`
3. Halt the entire run
4. Write `OVERNIGHT_RUN_HALTED.md` describing what failed
5. Do NOT continue

If passing test count is `>= 738`, continue to next phase.

This is the single most important rule. Hg wakes up to either clean progress or clean `05940a8`. Never corrupted middle state.

---

## No-touch list (NON-NEGOTIABLE)

These directories must NOT be modified by any phase in this run:

- `brain/governance/` (Phase 5.2 shipped, stable)
- `brain/quantum/` (Phase 5.19-5.23 shipped, stable)
- `brain/metacognition/` (Phase 5.25-5.26 shipped this morning, stable)
- `brain/curiosity/interference_reasoner.py` (Phase 5.24 shipped, stable)
- `brain/sleep/`, `brain/associative/`, `brain/episodic/`, `brain/working_memory/` (Path B shipped, stable)

If a phase needs to interact with these modules, it does so via *imports only*. Never edit.

If any phase finds itself wanting to modify a no-touch file, halt that phase and surface.

---

## Wave structure — strict sequential, no parallelism

```
WAVE A — Phase 6.5 Calibra arm resume       (LLM-bound, scheduled ~07:00)
WAVE B — Phase 5.5 continual learning       (pure code)
WAVE C — Phase 5.1b LLM adapter wiring      (pure code, Ollama-only — no API)
WAVE D — Affect / valence layer             (pure code, NEW MODULE)
WAVE E — Global workspace                   (pure code, NEW MODULE)
WAVE F — Phase 5.28 strategy module         (pure code, NEW MODULE, depends on D+E)

FINAL — reviewer summary
```

**Why sequential:** D imports may shape E's API. F depends on D and E. Parallel execution would create import-graph corruption identical to the OMNIX mistake. Sequential costs nothing — total wall clock for B-F is ~6-10 hours, fits overnight comfortably.

---

## Wave A — Phase 6.5 Calibra arm resume

**Schedule:** start when Max plan rate limit resets. Detect via:

```bash
echo "ping" | claude -p 2>&1 | head -3
```

If response succeeds, proceed. If it returns rate-limit error, sleep 30 minutes and retry. Retry up to 6 times (3 hours max wait). If still rate-limited after that, mark Wave A as `DEFERRED` and skip to Wave B.

**Goal:** complete Calibra arm of Phase 6.5 against existing baseline JSON `benchmarks/locomo/results/raw_baseline_6_5.json` (already at HEAD `05940a8`).

**Single command:**

```bash
cd ~/brain-experiments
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

**On rate limit during run:** the retry logic in `claude_code_adapter.py` (committed at `dbb452d` earlier) handles it — exponential backoff up to 600s, 5 retries per call. If a single call exhausts retries, mark that question as ERROR and continue. If >10% of questions error, halt Wave A only and continue to Wave B.

**Report generation (read spec for sections):**

```bash
python -c "
from benchmarks.locomo.report_generator import generate_report
generate_report(
    baseline='benchmarks/locomo/results/raw_baseline_6_5.json',
    calibra='benchmarks/locomo/results/raw_calibra_6_5.json',
    output='benchmarks/locomo/results/REPORT_6_5_2026-05-06.md',
    bootstrap_n=10000,
)
"
```

If `report_generator` doesn't exist with that exact API, the agent generates the report manually following the spec's "Required report sections" checklist.

**Commit:**

```
Phase 6.5 complete: LoCoMo Calibra arm + comparative report

Baseline F1=0.1675, J=0.75, EM=0.015 (committed at 05940a8 from previous session).
Calibra arm: F1=<X>, J=<Y>, EM=<Z>.
Δ F1: <D> (95% CI [<lo>, <hi>]).
Vindication assessment: <yes|partial|no>.

Methodology: full-drain Haiku extraction, recall-limit 15, equalized
context, Sonnet LLM-judge scorer. Bootstrap n=10000.

Citation: Maharana et al. 2024 (LoCoMo).
```

**Auto-rollback check.** Then proceed to Wave B.

---

## Wave B — Phase 5.5 continual learning hooks

**Goal:** online beta updates from accept/reject feedback on belief reliability. Per roadmap §1.6.

**Default decision (Hg has not pre-reviewed this — flagged):** Beta update happens at `network.observe_outcome(belief_id, outcome)` — outcome is a `Literal["confirmed", "contradicted"]`. Updates the belief's `reliability_alpha` and `reliability_beta` parameters. No retraining of any model — purely online tracking.

**Files to create:**

| File | Purpose |
|---|---|
| `brain/continual/__init__.py` | NEW — public API |
| `brain/continual/online_beta.py` | NEW — beta posterior update |
| `brain/continual/feedback.py` | NEW — `record_outcome` entry point |
| `brain/tests/test_continual_learning.py` | NEW — ~8 tests |

**API to ship:**

```python
# brain/continual/online_beta.py

from dataclasses import dataclass

@dataclass
class BetaPosterior:
    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        s = self.alpha + self.beta
        return (self.alpha * self.beta) / (s * s * (s + 1))


def update(prior: BetaPosterior, *, confirmed: bool) -> BetaPosterior:
    """Conjugate beta update. confirmed=True increments alpha; False increments beta."""
    if confirmed:
        return BetaPosterior(prior.alpha + 1, prior.beta)
    return BetaPosterior(prior.alpha, prior.beta + 1)


def update_many(prior: BetaPosterior, *, n_confirmed: int, n_contradicted: int) -> BetaPosterior:
    """Batch update — useful for sleep replay."""
    return BetaPosterior(prior.alpha + n_confirmed, prior.beta + n_contradicted)


# brain/continual/feedback.py

def record_outcome(network, belief_id: str, *, confirmed: bool) -> None:
    """Record a single outcome event for a belief. Updates reliability posterior."""
    # Implementation: read network.beliefs[belief_id].reliability,
    # convert to BetaPosterior, update, write back.
```

**Tests (~8):**

1. `test_beta_update_confirmed_increments_alpha`
2. `test_beta_update_contradicted_increments_beta`
3. `test_beta_mean_after_50_50_mix_approaches_half`
4. `test_beta_variance_decreases_with_observations`
5. `test_record_outcome_updates_belief_reliability`
6. `test_record_outcome_handles_unknown_belief_id`
7. `test_update_many_equivalent_to_repeated_singles`
8. `test_continual_module_imports_cleanly`

**Commit message:**

```
Phase 5.5: continual learning hooks (online beta updates)

brain/continual/ ships BetaPosterior, update, record_outcome. Online
conjugate update of belief reliability from accept/reject outcomes.
No model retraining — purely posterior tracking.

8 new tests. Additive API, no edits to existing modules.

Roadmap §1.6 closed.
```

**Auto-rollback check.** Then proceed to Wave C.

---

## Wave C — Phase 5.1b LLM adapter wiring (Ollama only — no API)

**Goal:** wire Phi-4 via Ollama as a local LLM adapter, parallel to the existing `ClaudeCodeAdapter`. Per roadmap §1.7.

**Default decision (Hg not pre-reviewed):** Build `OllamaExtractor` only — no `OpusExtractor`, no API-based variant in this run. Ollama is $0 forever, no rate limits, runs on Hg's Lenovo. The API variant can ship later.

**Pre-flight requirement:** Ollama must be installed and `phi-4-mini` (or whichever phi variant is locally cached) must be available. If `ollama list` shows no phi model, halt Wave C and skip to Wave D — Wave C can be retried later when a model is downloaded.

**Files to create:**

| File | Purpose |
|---|---|
| `brain/extraction/ollama_adapter.py` | NEW — OllamaExtractor class |
| `brain/extraction/__init__.py` | MODIFY — export OllamaExtractor |
| `brain/tests/test_ollama_adapter.py` | NEW — ~6 tests with mocking (no live model calls in tests) |

**API to ship:**

```python
# brain/extraction/ollama_adapter.py

import subprocess
import json
from brain.extraction.base import Extractor, Triple

class OllamaExtractor(Extractor):
    def __init__(self, model: str = "phi4-mini", timeout_s: int = 120):
        self.model = model
        self.timeout_s = timeout_s

    def extract(self, text: str) -> list[Triple]:
        """Call ollama, parse JSON-line triples from response."""
        prompt = self._build_extraction_prompt(text)
        result = subprocess.run(
            ["ollama", "run", self.model, prompt],
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
        )
        return self._parse_triples(result.stdout)
```

**Tests (~6):**

1. `test_ollama_adapter_constructs_with_default_model`
2. `test_ollama_adapter_builds_extraction_prompt`
3. `test_ollama_adapter_parses_triples_from_response` (mock subprocess)
4. `test_ollama_adapter_handles_malformed_response`
5. `test_ollama_adapter_handles_timeout` (mock TimeoutExpired)
6. `test_ollama_adapter_registered_in_extraction_init`

**Commit message:**

```
Phase 5.1b: Ollama LLM adapter (local Phi-4)

brain/extraction/ollama_adapter.py — local-first extractor sibling to
ClaudeCodeAdapter. Calls `ollama run <model>` via subprocess, parses
JSON triples. $0 forever, no rate limits, runs on local CPU/iGPU.

API variant (OpusExtractor) deferred — local-first wedge sufficient
for current thesis.

6 new tests. Additive API, no edits to existing modules.

Roadmap §1.7 closed (local arm).
```

**Auto-rollback check.** Then proceed to Wave D.

---

## Wave D — Affect / valence layer (NEW MODULE)

**Goal:** add valence (good/bad) and arousal (urgent/calm) tags to every Belief. Per Lisa Feldman Barrett's constructed-emotion theory and Damasio's somatic markers. Roadmap-flagged as the highest-leverage missing brain-like component.

**Default decisions (Hg not pre-reviewed — flagged hard):**

1. **Where it lives:** `brain/affect/` as a separate module, NOT modified into existing Belief class. The affect data is stored in a parallel `AffectRegistry` keyed by `belief_id`. This avoids touching every existing belief test.
2. **Valence range:** `[-1.0, +1.0]` (negative-to-positive). 0 is neutral.
3. **Arousal range:** `[0.0, 1.0]` (calm-to-urgent). 0 is calm.
4. **Default values for new beliefs:** valence=0.0, arousal=0.0 (affectively neutral).
5. **Update mechanism:** explicit `affect.tag(belief_id, valence, arousal)` API. No automatic affect inference from text in this version — that would require an LLM call and v1 is pure code.
6. **No reads from existing modules** in this phase. The affect registry sits there silently. Curiosity/sleep/governance integration is FUTURE WORK, not this phase.

If any of those defaults look wrong on review, the affect layer is small enough to revert and rebuild — not load-bearing yet.

**Files to create:**

| File | Purpose |
|---|---|
| `brain/affect/__init__.py` | NEW — public API |
| `brain/affect/registry.py` | NEW — AffectTag dataclass + AffectRegistry |
| `brain/affect/persistence.py` | NEW — JSON save/load |
| `brain/tests/test_affect.py` | NEW — ~10 tests |

**API to ship:**

```python
# brain/affect/registry.py

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class AffectTag:
    valence: float   # [-1.0, +1.0]
    arousal: float   # [0.0, 1.0]
    
    def __post_init__(self):
        if not -1.0 <= self.valence <= 1.0:
            raise ValueError(f"valence out of range: {self.valence}")
        if not 0.0 <= self.arousal <= 1.0:
            raise ValueError(f"arousal out of range: {self.arousal}")


class AffectRegistry:
    """Parallel storage of (valence, arousal) per belief_id."""
    
    def __init__(self):
        self._tags: dict[str, AffectTag] = {}
    
    def tag(self, belief_id: str, valence: float, arousal: float) -> None:
        self._tags[belief_id] = AffectTag(valence, arousal)
    
    def get(self, belief_id: str) -> AffectTag:
        return self._tags.get(belief_id, AffectTag(0.0, 0.0))
    
    def has_tag(self, belief_id: str) -> bool:
        return belief_id in self._tags
    
    def remove(self, belief_id: str) -> None:
        self._tags.pop(belief_id, None)
    
    def all_tagged(self) -> dict[str, AffectTag]:
        return dict(self._tags)
    
    def by_arousal_descending(self) -> list[tuple[str, AffectTag]]:
        return sorted(self._tags.items(), key=lambda x: -x[1].arousal)
    
    def by_valence_magnitude(self) -> list[tuple[str, AffectTag]]:
        return sorted(self._tags.items(), key=lambda x: -abs(x[1].valence))
```

**Tests (~10):**

1. `test_affect_tag_valence_range_validation`
2. `test_affect_tag_arousal_range_validation`
3. `test_affect_tag_immutable`
4. `test_registry_starts_empty`
5. `test_registry_tag_and_get`
6. `test_registry_get_returns_neutral_for_untagged`
7. `test_registry_has_tag_correct`
8. `test_registry_by_arousal_descending`
9. `test_registry_by_valence_magnitude`
10. `test_registry_persistence_roundtrip` (save → load → equal)

**Commit message:**

```
Phase 5.X (affect): valence/arousal layer (NEW MODULE)

brain/affect/ ships AffectTag and AffectRegistry. Parallel storage of
(valence, arousal) per belief_id. Foundation for affective gating of
attention and memory consolidation per Barrett constructed-emotion theory
and Damasio somatic markers.

This phase ships the substrate only. Integration with curiosity/sleep/
governance is future work.

Default decisions (subject to review):
- Valence range [-1, +1], arousal [0, 1]
- New beliefs default to (0, 0) — affectively neutral
- Explicit tag() API; no LLM-based auto-inference in v1
- Parallel registry — no modification of existing Belief class

10 new tests. Additive API, zero edits to existing modules.

Citation: Barrett (2017) The theory of constructed emotion;
Damasio (1994) Descartes' Error.
```

**Auto-rollback check.** Then proceed to Wave E.

---

## Wave E — Global workspace (NEW MODULE)

**Goal:** broadcast-bus state shared across modules. Per Baars (1988), Dehaene global workspace, Bengio consciousness prior. Roadmap-flagged as the structural unification missing piece.

**Default decisions (Hg not pre-reviewed — flagged hard):**

1. **Where it lives:** `brain/workspace/` separate module, NOT modified into network core.
2. **What it broadcasts:** `WorkspaceState` with fields `current_focus_belief_id: Optional[str]`, `current_query: Optional[str]`, `current_uncertainty: float`, `goal_id: Optional[str]`, `timestamp: float`.
3. **Read-only by default:** `read()` returns a snapshot. `write()` is explicit and only certain modules call it.
4. **No automatic broadcast to other modules in this phase.** Workspace sits there. Future phases wire reads from curiosity, sleep, governance, etc.
5. **Single instance per network** — singleton-style. `Workspace.get(network)` returns the network's workspace.

**Files to create:**

| File | Purpose |
|---|---|
| `brain/workspace/__init__.py` | NEW — public API |
| `brain/workspace/state.py` | NEW — WorkspaceState dataclass |
| `brain/workspace/workspace.py` | NEW — Workspace class with read/write |
| `brain/tests/test_workspace.py` | NEW — ~8 tests |

**API to ship:**

```python
# brain/workspace/state.py

from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass(frozen=True)
class WorkspaceState:
    current_focus_belief_id: Optional[str] = None
    current_query: Optional[str] = None
    current_uncertainty: float = 0.0
    goal_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


# brain/workspace/workspace.py

class Workspace:
    """Singleton-style broadcast bus for current cognitive focus."""
    
    def __init__(self):
        self._state = WorkspaceState()
    
    def read(self) -> WorkspaceState:
        return self._state
    
    def write(self, **updates) -> WorkspaceState:
        """Write a new state with updates merged over current state."""
        current = self._state
        new_fields = {
            'current_focus_belief_id': updates.get('current_focus_belief_id', current.current_focus_belief_id),
            'current_query': updates.get('current_query', current.current_query),
            'current_uncertainty': updates.get('current_uncertainty', current.current_uncertainty),
            'goal_id': updates.get('goal_id', current.goal_id),
            'timestamp': time.time(),
        }
        self._state = WorkspaceState(**new_fields)
        return self._state
    
    def clear(self) -> None:
        self._state = WorkspaceState()
```

**Tests (~8):**

1. `test_workspace_starts_empty`
2. `test_workspace_read_returns_snapshot`
3. `test_workspace_write_partial_updates_merge`
4. `test_workspace_write_advances_timestamp`
5. `test_workspace_clear_resets`
6. `test_workspace_state_immutable`
7. `test_workspace_write_returns_new_state`
8. `test_workspace_module_imports_cleanly`

**Commit message:**

```
Phase 5.X (workspace): global workspace broadcast bus (NEW MODULE)

brain/workspace/ ships WorkspaceState and Workspace. Read/write API for
current cognitive focus, query, uncertainty, goal. Foundation for the
unified attention substrate per Baars 1988, Dehaene global workspace
theory, Bengio consciousness prior.

This phase ships the bus only. Integration with curiosity/drainer/sleep
is future work.

Default decisions (subject to review):
- Singleton-style per network
- Explicit write() API; no auto-broadcast
- Frozen state snapshots (immutability for safety)

8 new tests. Additive API, zero edits to existing modules.

Citation: Baars (1988) A Cognitive Theory of Consciousness;
Dehaene (2014) Consciousness and the Brain;
VanRullen & Kanai (2021) Deep Learning and the Global Workspace Theory.
```

**Auto-rollback check.** Then proceed to Wave F.

---

## Wave F — Phase 5.28 strategy module (NEW MODULE — depends on D and E)

**Goal:** "knows which problem is worth solving" layer. Per the conversation that led to this run.

**Default decisions (Hg not pre-reviewed — flagged hardest because most architectural):**

1. **Heuristic v1, no LLM in the loop.** Strategy decisions are computed by formula, not language model. Cheaper, deterministic, testable. LLM-augmented v2 is FUTURE WORK.
2. **Goal stack with valence weighting** — uses Wave D's affect layer. Goals are tagged with valence (importance) and arousal (urgency).
3. **Tractability predictor** is a simple frequency model — fraction of past `Goal` records with similar tags that completed successfully. NOT a neural net, NOT an LLM call.
4. **Strategy_query returns a `Recommendation`** with `do | dont | wait | pivot` action and a reasoning string.
5. **No agency.** Calibra cannot autonomously act on its strategy recommendations. It produces *recommendations* that Hg or external orchestration consumes. This explicitly avoids the EU AI Act agentic-system regulatory tier.

**Files to create:**

| File | Purpose |
|---|---|
| `brain/strategy/__init__.py` | NEW — public API |
| `brain/strategy/goal.py` | NEW — Goal dataclass with affect tags |
| `brain/strategy/goal_stack.py` | NEW — priority queue keyed by valence × arousal |
| `brain/strategy/tractability.py` | NEW — frequency-based predictor |
| `brain/strategy/cost.py` | NEW — time/compute estimator |
| `brain/strategy/path_health.py` | NEW — dying-direction detector |
| `brain/strategy/strategy_query.py` | NEW — synthesizer |
| `brain/tests/test_strategy.py` | NEW — ~12 tests |

**API to ship (concise version):**

```python
# brain/strategy/strategy_query.py

from dataclasses import dataclass
from typing import Literal
from brain.strategy.goal import Goal
from brain.strategy.tractability import predict_tractability
from brain.strategy.cost import estimate_cost
from brain.strategy.path_health import path_dying


Action = Literal["do", "dont", "wait", "pivot"]


@dataclass(frozen=True)
class Recommendation:
    goal_id: str
    action: Action
    score: float
    tractability: float
    cost: float
    path_health: float
    reasoning: str


def strategy_query(network, goal: Goal) -> Recommendation:
    t = predict_tractability(network, goal)
    c = estimate_cost(network, goal)
    h = path_dying(network, goal)
    
    # Score = (valence_magnitude × arousal × tractability) / (cost × dying_penalty)
    affect = network.affect.get(goal.id) if hasattr(network, 'affect') else None
    valence_mag = abs(affect.valence) if affect else 0.5
    arousal = affect.arousal if affect else 0.5
    
    score = (valence_mag * arousal * t) / max(c * (1 + h), 0.01)
    
    if score > 0.6:
        action: Action = "do"
    elif score < 0.1:
        action = "dont"
    elif h > 0.7:
        action = "pivot"
    else:
        action = "wait"
    
    return Recommendation(
        goal_id=goal.id,
        action=action,
        score=score,
        tractability=t,
        cost=c,
        path_health=h,
        reasoning=f"valence={valence_mag:.2f}, arousal={arousal:.2f}, tractability={t:.2f}, cost={c:.2f}, dying={h:.2f}",
    )
```

**Tests (~12):**

1. `test_goal_dataclass_with_affect`
2. `test_goal_stack_prioritizes_by_valence_arousal_product`
3. `test_tractability_with_no_history_returns_neutral`
4. `test_tractability_with_all_failures_returns_low`
5. `test_tractability_with_all_successes_returns_high`
6. `test_cost_estimator_uses_past_phase_durations`
7. `test_path_health_detects_diminishing_eig`
8. `test_strategy_query_recommends_do_for_high_score`
9. `test_strategy_query_recommends_dont_for_low_score`
10. `test_strategy_query_recommends_pivot_when_path_dying`
11. `test_strategy_query_recommends_wait_in_middle`
12. `test_strategy_query_no_agency_returns_recommendation_only`

**Commit message:**

```
Phase 5.28: strategy module — recommendations only, no agency (NEW MODULE)

brain/strategy/ ships Goal, GoalStack, tractability/cost/path_health
predictors, and strategy_query() returning Recommendation(do|dont|wait|pivot).

Heuristic v1 — no LLM in loop. Pure code, deterministic, testable.
LLM-augmented v2 deferred.

CRITICAL: Calibra produces RECOMMENDATIONS only. Does not act
autonomously. EU AI Act agentic-system tier explicitly avoided.

Default decisions (subject to review):
- Score = (|valence| × arousal × tractability) / (cost × (1+dying))
- Action thresholds: do>0.6, dont<0.1, pivot if dying>0.7, else wait
- Tractability is frequency-based, not neural

Depends on Wave D (affect) for valence/arousal — soft dependency,
falls back to (0.5, 0.5) defaults if affect module not present.

12 new tests. Additive API, zero edits to existing modules.

Roadmap §2.x closed (problem-worth-solving layer, recommendation-only variant).
```

**Auto-rollback check.** Then FINAL.

---

## FINAL — Reviewer summary

After all waves complete (or some halted):

```bash
cd ~/brain-experiments
git log --oneline 05940a8..HEAD
CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q 2>&1 | tail -3
```

Generate `docs/RESEARCH_NOTE_OVERNIGHT_2026-05-06.md` containing:

1. Per-wave status: SHIPPED, DEFERRED, BLOCKED, or HALTED
2. Commit hashes for shipped waves
3. Test count delta from 738 baseline
4. Phase 6.5 headline numbers (if Wave A shipped)
5. List of every default decision flagged in this MD that needs Hg's morning review
6. Honest "what surprised me" section per wave
7. Recommended next actions for Hg

**Citations expected** (web-search if needed):
- Maharana et al. 2024 (LoCoMo)
- Barrett 2017 (constructed emotion)
- Damasio 1994 (somatic markers)
- Baars 1988 (global workspace)
- Dehaene 2014 (global workspace)
- VanRullen & Kanai 2021 (deep learning + global workspace)

---

## Hard rules (NON-NEGOTIABLE — same across every wave)

1. **Co-author trailer rule:** NEVER add `Co-Authored-By:`. Verify after every commit:
   ```bash
   git log -1 --pretty=full | grep -i "co-author" || echo "OK clean"
   ```

2. **Auto-rollback rule:** test count must not drop below 738. If it does, `git reset --hard HEAD~1`, halt, write `OVERNIGHT_RUN_HALTED.md`.

3. **No-touch list:** see top of file. Never modified.

4. **Sequential, not parallel:** waves run B → C → D → E → F in strict order. Wave A is async-scheduled to Max plan reset.

5. **Default decisions are documented in commit messages** so Hg can review at-a-glance which architectural choices were made unsupervised.

6. **No `claude -p` calls except in Wave A.** Waves B-F are pure code, $0, deterministic.

7. **Halt on first failure within a wave.** Do not "fix and continue" within a wave — halt that wave, mark BLOCKED, continue to next wave only if no-touch list is intact.

8. **Calibra MCP write-back at end of each shipped wave** with brief status — already standard pattern.

9. **Skill invocation:** `/godmode-engineer-prompter` at start of every wave, `/godmode` for complex implementation work.

10. **No silent edits to specs/roadmap.** This run does not touch `MASTER_ROADMAP.md`, `THESIS.md`, or any `*_SPEC.md` file.

---

## What Hg wakes up to, expected outcomes

**Best case (all waves ship):**
- Phase 6.5 fully shipped with comparative report
- 5 new modules: continual, ollama_adapter (in extraction), affect, workspace, strategy
- Test count: 738 → ~782 (44 new tests)
- 6 commits past `05940a8`
- 1 research note

**Expected case (some waves blocked):**
- Wave A may defer if Max plan still rate-limited at 7 AM (3-6 hour reset is variable)
- Wave C may skip if Ollama+phi not installed locally
- Waves B, D, E, F should all ship (pure code, no external deps)
- Test count: 738 → ~770 (32 new tests if C skips)
- 4-5 commits past `05940a8`

**Worst case (auto-rollback fires):**
- HEAD reset to `05940a8`
- `OVERNIGHT_RUN_HALTED.md` written
- Hg reviews what failed, fixes by hand or ignores

In all three cases, working tree is clean and revertible. No stuck middle state.

---

## Launch command — paste into fresh Claude Code session

```
/godmode-engineer-prompter

Read PHASES_5_5_5_1b_5_28_AFFECT_WORKSPACE_OVERNIGHT.md in full before
acting. Then execute the 5-wave overnight build per its instructions.

Anchor commit is 05940a8. This is the revert point. Auto-rollback rule
is non-negotiable: any wave that drops pytest below 738 triggers
git reset --hard HEAD~1 immediately and halts the run.

No-touch list: brain/governance, brain/quantum, brain/metacognition,
brain/curiosity/interference_reasoner.py, brain/sleep, brain/associative,
brain/episodic, brain/working_memory.

Wave A is async — schedule against Max plan reset. Start B-F immediately,
sequentially, pure code, $0.

FULL AUTONOMY between waves. Halt only on no-touch violation,
auto-rollback trigger, or Wave A actually completing.

CO-AUTHOR TRAILER RULE: never add. Strip any. Verify each commit.

CITATION REQUIREMENT: every new module's docstring cites real source.
Web-search 2025-2026 papers when stuck >2 attempts.

Final reviewer agent generates docs/RESEARCH_NOTE_OVERNIGHT_2026-05-06.md
with all default decisions flagged for Hg's morning review.

GO.
```

---

## Last words — recorded plainly

If this run produces corrupted state, the failure mode was: Hg overrode safety recommendations at 3 AM after 17 hours of work, in pursuit of momentum, and Claude wrote the file rather than refuse harder. The defaults in this MD will fail in subtle ways that need fresh-eyes review.

The auto-rollback rule and the no-touch list exist precisely because of this. As long as those hold, the worst case is wasted overnight compute, not corrupted weeks of work.

Hg: review the default-decision flags in each commit message tomorrow. Some will be wrong. The affect range, the strategy scoring formula, the workspace singleton choice — these are all defensible defaults but they're not the only reasonable defaults. Plan a review session before building anything else on top of these modules.

Sleep.
