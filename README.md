# CALIBRA Brain Experiments 🧠

CALIBRA is a local cognitive-runtime research project. It began as a calibrated
belief network for helping LLMs know when to answer, hedge, or abstain. It has
grown into a broader brain-inspired system with memory, context building,
skills, replay, immune checks, local model organs, MCP tools, and guarded
plan-only autonomy.

This is not a hosted app or a production SaaS. It is a local, test-heavy
research codebase where the default posture is: stay deterministic, stay safe,
and prove behavior with tests.

## Where Things Stand 🚦

- Active branch: `active-inference`
- Python package metadata: `calibra`, Python `>=3.10`
- Runtime smoke command: `python -m brain.cortex.calibra_runtime`
- MCP server command: `python -m brain.mcp.server`
- Last full verification: `925 passed`

## What Calibra Does ✨

Calibra is best understood as a set of layers that work together.

### 1. Calibrated Beliefs

The original core is about uncertainty-aware beliefs: Gaussian beliefs,
categorical beliefs, Bayesian updates, reliability gates, conformal calibration,
counterfactuals, hierarchy, and free-energy-style scoring.

In plain English: Calibra tries to track what it knows, how strongly it knows
it, and when it should say "I do not have enough evidence."

### 2. Memory

Calibra has multiple memory systems:

- working memory
- episodic memory
- graph memory
- associative recall
- local vault persistence
- sleep/replay loops
- curiosity questions
- consolidation

The memory layer is not just a key-value store. It tracks trust, freshness,
evidence, contradictions, and links between facts.

### 3. Context

The runtime builds compact `ContextPacket` objects from graph memory. These
packets are designed to give a model useful evidence without pretending missing
facts exist.

### 4. Runtime and Organs

`CalibraRuntime` can run with:

- a deterministic mock organ for tests and smoke runs
- a Hugging Face text organ
- a SmolLM2 local organ

The local-model path is optional and lazy-loaded.

### 5. Ingestion and Extraction

Calibra can ingest text from different sources and extract structured claims
using regex, mock extractors, Claude Code-style hooks, and Ollama-style
adapters.

### 6. Skills, Replay, and Teachers

The repo includes a skill genome, trigger matching, validators, replay events,
training candidates, teacher council consensus, and dataset-example builders.

These pieces support learning from runs without silently training or mutating a
model.

### 7. Governed Autonomy

The newest layer adds a guarded autonomy system:

- structured `ActionIntent` objects
- goals and missions
- deterministic planner
- policy gate
- approval ledger
- plan-only mission runtime
- safe low-risk local tools
- integrated memory + skill + immune review

The important bit: autonomy starts as planning, not execution.

### 8. Homeostasis and Evolution

Calibra also has early self-maintenance and evaluation tools:

- contradiction pressure
- low-trust memory ratio
- stale/quarantined memory signals
- cognitive temperature
- deterministic skill mutation
- benchmark-gated candidate selection

This is governance around future self-improvement, not model training.

## Repository Tour 🗺️

```text
brain/
  core/              Beliefs, calibration, inference, hierarchy, BMR
  memory/            Persistence-facing memory helpers
  working_memory/    Short-term working-memory store and decay
  episodic/          Episode store and consolidation
  sleep/             Idle detection, replay, contradiction checks, snapshots
  associative/       Hopfield-style associative recall
  curiosity/         Question generation, EIG scoring, curiosity store
  graph_memory/      Nodes, edges, traversal, quantum traversal
  context/           Context packets and graph context builder
  cortex/            CalibraRuntime smoke/runtime orchestration
  organs/            Mock, Hugging Face text, SmolLM2 organs
  extraction/        Regex, mock, Claude/Ollama-style extraction adapters
  ingestion/         Source documents, graph writer, evidence linker
  reality/           Freshness, source trust, truth packets
  immune/            Poison/stale/contradiction guards and quarantine
  bridge/            Memory headers and prompt-injection context bridge
  privacy/           Sensitivity, delete requests, approval queues
  storage/           Local vault, memory policy, snapshots, serializers
  connectors/        SDK/session/tool protocol glue
  mcp/               Calibra MCP server, tools, persistence, queue
  governance/        Intent maps, predicates, governance filters
  research/          Read-only paper, URL, and GitHub ingestion helpers
  skills/            Skill model, compiler, validators, trigger matcher
  replay/            Replay events/results/scanners/training candidates
  teachers/          Teacher council, consensus, dataset builders
  datasets/          Exportable Calibra JSONL dataset rows/manifests
  autonomy/          Intents, goals, planner, policy gate, plan-only runtime
  tools/             Safe local tool abstraction and dry-run executor
  homeostasis/       Stability signals and recommended maintenance actions
  evolution/         Learning event log
  evolution_arena/   Deterministic skill variants and evaluator
  benchmark_gate/    Micro-evolution benchmark gate
  benchmarks/        Calibration and hallucination benchmark runners
benchmarks/          LoCoMo, HaluEval, Kalshi, SEEK, cross-benchmark harnesses
docs/                Design notes and research notes
```

The root `PHASE*`, `PATH*`, roadmap, audit, and notebook files are part of the
research history. If you are new here, start with `MASTER_ROADMAP.md`,
`LAB_NOTEBOOK.md`, and `RESULTS.md`.

## Safety Model 🛡️

Calibra is intentionally conservative.

- Default autonomy mode is plan-only.
- No action should happen without a structured intent.
- Critical actions are blocked by default.
- High-risk actions require approval objects.
- Safe tool execution is dry-run first.
- Safe tools do not run arbitrary shell commands.
- Tests should not perform live network requests.
- Dataset export does not train or fine-tune models.
- New runtime timestamps are timezone-aware UTC.

## Quick Start ⚡

Run the default smoke test:

```bash
python -m brain.cortex.calibra_runtime
```

Expected output includes:

```text
Calibra Alien Core V0 smoke test
organ: mock
memory: graph enabled
context: packet generated
status: ok
```

Run the optional SmolLM2 smoke test:

```bash
CALIBRA_USE_LOCAL_MODEL=1 python -m brain.cortex.calibra_runtime
```

Expected output includes:

```text
organ: smollm2
local_generation: ok
status: ok
```

If the local-model path is missing dependencies, install `torch` and
`transformers` in your environment.

## MCP Server 🔌

`.mcp.json` defines the Calibra MCP server:

```bash
python -m brain.mcp.server
```

The MCP server exposes tools for observation, text ingestion, calibrated query,
recall, status, belief listing, feedback, consolidation, queue draining,
working memory, episodic memory, sleep replay, associative recall, and
curiosity workflows.

For deterministic tests, keep the background drainer off:

```bash
CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q
```

## Tests ✅

Full acceptance suite:

```bash
CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q
```

Focused governed-autonomy/evolution suite:

```bash
CALIBRA_DRAIN_DISABLED=1 pytest -q \
  brain/tests/test_dataset_export.py \
  brain/tests/test_autonomy_intent.py \
  brain/tests/test_autonomy_planner.py \
  brain/tests/test_autonomy_policy_gate.py \
  brain/tests/test_autonomy_mission_runtime.py \
  brain/tests/test_safe_tools.py \
  brain/tests/test_homeostasis.py \
  brain/tests/test_evolution_arena.py \
  brain/tests/test_integrated_autonomy.py \
  brain/tests/test_benchmark_gate.py \
  brain/tests/test_autonomy_evolution_wave_integration.py
```

There are 80+ focused test files under `brain/tests/`, plus benchmark harnesses
under `benchmarks/` and `brain/benchmarks/`.

## Benchmarks 📊

Calibration benchmark:

```bash
python brain/benchmarks/run_calibration_benchmark.py
python brain/benchmarks/run_calibration_benchmark.py --verbose
```

Hallucination benchmark:

```bash
python -m brain.benchmarks.run_hallucination_benchmark
python -m brain.benchmarks.run_hallucination_benchmark --quick
```

Additional benchmark scaffolds live here:

- `benchmarks/locomo/`
- `benchmarks/halu_eval/`
- `benchmarks/kalshi/`
- `benchmarks/seek/`
- `benchmarks/cross_benchmark_synthesis.py`

Some benchmark reports are methodology or placeholder scaffolds until live data
is supplied. Read the runner and report before treating numbers as final.

## Environment Variables 🧰

```text
CALIBRA_DRAIN_DISABLED=1          Disable MCP background drainer in tests
CALIBRA_USE_LOCAL_MODEL=1         Use SmolLM2 organ instead of mock organ
CALIBRA_EXTRACTOR=claude_code     Select extractor for MCP background drain
CALIBRA_EXTRACTOR=noop            Disable live LLM extraction
CALIBRA_DRAIN_INTERVAL_SECONDS    Background drain interval
CALIBRA_CONSOLIDATE_INTERVAL_HOURS
CALIBRA_COMPACT_INTERVAL_HOURS
CALIBRA_COMPACT_RETAIN_DAYS
```

## Development Rules 🛠️

- Keep deterministic behavior as the default.
- Preserve plan-only autonomy unless a change explicitly adds guarded
  execution.
- Prefer existing graph, context, store, and session APIs over ad hoc parsing.
- Validate inputs at module boundaries.
- Add focused tests for every new module or behavior.
- Do not commit secrets, credentials, `.env` files, caches, or generated
  `__pycache__` content.
- Do not add `Co-Authored-By` trailers to commits.

## Best Reading Order 📚

1. `RESULTS.md` for the Phase 3 calibrated-generation result.
2. `LAB_NOTEBOOK.md` for chronological experiment notes.
3. `MASTER_ROADMAP.md` for the long-range architecture.
4. `AUDIT_2026-05-04.md` for an older repository audit baseline.
5. `docs/LAYER_3_DESIGN.md` and `docs/LAYER_3_REFERENCES.md` for the
   quantum-inspired layer.

## Caveats 🚧

- Most `brain/` usage assumes running from the repository root.
- Hugging Face-backed organs are optional and lazy-loaded.
- Some benchmark suites are scaffolds or require external datasets.
- The autonomy/evolution layers are governance scaffolding. They are not
  autonomous internet crawling, arbitrary shell execution, message sending,
  model training, or file deletion.
