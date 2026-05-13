# CALIBRA

Calibra is a local, safety-oriented cognitive runtime. It is built around:

- uncertainty-calibrated belief storage
- graph memory with evidence links
- context extraction for model prompts
- read-only research ingestion with claim quality and immune filtering
- governance hooks for autonomy and planning
- deterministic testing and reproducibility

This repository includes both the Python runtime and a production-ready Next.js desktop UI in `apps/desktop`.

Current branch: `active-inference`

---

## What Calibra Is

Calibra is a layered memory system designed to reduce unsupported claims by:

1. Ingesting observations from text, files, and curated research sources.
2. Normalizing and scoring claims into graph nodes with evidence links.
3. Running trust/calibration checks and immune filtering.
4. Building compact context packets for model-facing workloads.
5. Applying governed autonomy controls before any action-like behavior.

Calibra can run with a mock organ (default) or a local model path for lightweight local inference.

---

## How It Works (End-to-End)

Think of a single request flow:

1. Input arrives (query, tool call, text, or source snippet).
2. A source is converted into a `SourceDocument`.
3. Claim extraction runs and generates candidate belief nodes.
4. Quality gate drops weak/boilerplate/vague content.
5. Dedup gate prevents duplicate claims and duplicate source writes.
6. Immune scan evaluates toxic/prompt-risk content and quarantines unsafe claims.
7. Safe claims are written as belief nodes linked to evidence edges.
8. Context builder emits `ContextPacket` for downstream answering or summarization.
9. Optional autonomy planner/runtime executes plan-only policies, not unconstrained actions.

Core flow in code:

- `brain/internet_agent/read_only_agent.py` for read-only source handling.
- `brain/research/research_pipeline.py` for research ingestion.
- `brain/research/claim_quality.py` and `brain/research/dedup.py` for filtering.
- `brain/immune` for poison/unsafe claim detection.
- `brain/context` for context packet generation.
- `brain/autonomy` for governed mission/runtime flow.

---

## Install

### 1) Prerequisites

- Python 3.10+
- Git
- Optional for local LLM:
  - `torch`
  - `transformers`

### 2) Clone

```bash
git clone <your-fork-or-origin-url> calibra
cd calibra
```

### 3) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 4) Install from source

```bash
python -m pip install -e .
```

This enables running modules with `python -m brain...` from the repository root.

### 5) Optional: enable local model dependencies

```bash
python -m pip install torch transformers
```

Calibra's local model path is best-effort: if dependencies are missing, code
falls back to mock/remote-agnostic paths safely.

### 6) (Optional) Download SmolLM2 weights

```bash
python download_model.py
```

This is optional and only required if you want local model responses with
`CALIBRA_USE_LOCAL_MODEL=1`.

### 7) Install the desktop UI

```bash
cd apps/desktop
npm install
```

Start the UI:

```bash
npm run dev
```

If the backend is running on a different host/port, set:

```bash
export NEXT_PUBLIC_CALIBRA_API_URL=http://127.0.0.1:8765
```

---

## Run It

### Quick smoke (mock organ, no external model)

```bash
python -m brain.cortex.calibra_runtime
```

Expect output including:

```text
Calibra Alien Core V0 smoke test
organ: mock
memory: graph enabled
context: packet generated
status: ok
```

### Local model smoke (optional)

```bash
CALIBRA_USE_LOCAL_MODEL=1 python -m brain.cortex.calibra_runtime
```

If local model dependencies are available, output includes:

```text
local_generation: ok
```

### MCP server (if you use the tool bridge)

```bash
python -m brain.mcp.server
```

### Product API runtime smoke (JSON)

```bash
python -m brain.product_api.runtime_status
```

### Omnix sidecar CLI (optional)

If you also work with the local coding sidecar, use the separate `omnix` package
entrypoint:

```bash
omnix recall-and-augment "How does inference latency affect throughput?"
```

And API usage:

```python
from omnix import recall_and_augment
print(recall_and_augment("How does inference latency affect throughput?").augmented_prompt)
```

### Runtime status summary from Python

```python
from brain.product_api import build_overview, build_runtime_status
from brain.graph_memory import InMemoryGraphMemory

graph = InMemoryGraphMemory()
status = build_runtime_status(graph=graph)
overview = build_overview(graph=graph)
```

---

## How to Use (Common Paths)

### 1) Ingest text into research memory

```python
from brain.research import fetch_from_text, ingest_research_source
from brain.storage import MemoryPolicy
from brain.graph_memory import InMemoryGraphMemory

graph = InMemoryGraphMemory()
source = fetch_from_text(
    "https://example.com/article",
    "Model inference latency is stable after the patch.",
    source_type="web_page",
)
result = ingest_research_source(
    source,
    graph,
    policy=MemoryPolicy(storage_mode="local_only"),
)
print(result.claim_node_ids)
```

### 2) Use the read-only internet agent

```python
from brain.graph_memory import InMemoryGraphMemory
from brain.internet_agent import ReadOnlyInternetAgent

graph = InMemoryGraphMemory()
agent = ReadOnlyInternetAgent(graph)
out = agent.run(
    "What changed in benchmark timing?",
    source_texts=("Model API latency improved after this release.",),
)
print(out.accepted_claim_ids)
print(out.context_packet.facts)
```

The internet agent is user-driven and supports mocked source input for tests.
It does not perform autonomous crawling by default.

### 3) Run memory quality review

```python
from brain.memory_quality import run_memory_quality_report

report = run_memory_quality_report(graph)
print(report.duplicate_groups)
print(report.recommended_actions)
```

### 4) Inspect model manager

```python
from brain.models import LocalModelManager

manager = LocalModelManager()
for model in manager.list_models():
    print(model.id, model.name, model.status)
manager.set_active("smollm2")
print(manager.get_active())
```

### 5) Build product summaries

```python
from brain.product_api import build_memory_summary, build_model_summary, build_overview
from brain.graph_memory import InMemoryGraphMemory

graph = InMemoryGraphMemory()
print(build_memory_summary(graph))
print(build_model_summary())
print(build_overview(graph=graph).keys())
```

---

## Environment Variables

| Variable | Purpose |
|---|---|
| `CALIBRA_DRAIN_DISABLED=1` | Disables background MCP queue drainer for deterministic tests |
| `CALIBRA_USE_LOCAL_MODEL=1` | Forces local SmolLM2 organ path in runtime smoke |
| `CALIBRA_EXTRACTOR` | `claude_code` (default), `noop`, `mock` |
| `CALIBRA_DRAIN_INTERVAL_SECONDS` | MCP drainer poll interval |
| `CALIBRA_CONSOLIDATE_INTERVAL_HOURS` | Consolidation interval |
| `CALIBRA_COMPACT_INTERVAL_HOURS` | Memory compaction interval |
| `CALIBRA_COMPACT_RETAIN_DAYS` | Retention window for compaction |

---

## Safety and Constraints (Implemented)

- Desktop UI available in `apps/desktop` (Next.js).
- No model training or weight mutation during normal workflow.
- No autonomous internet crawling.
- Read-only user-supplied source paths for research ingestion tests.
- No live network calls in tests.
- Immune scan occurs before graph write for external source claims.
- UTC timestamps and timezone-aware `datetime` usage for status/report payloads.

---

## Repository Layout (Key Packages)

```text
brain/
  context/                ContextPacket and GraphContextBuilder
  cortex/                 Runtime orchestration and smoke entrypoint
  graph_memory/           In-memory graph node/edge model
  ingestion/              Claim extraction and graph writing
  research/               Source fetchers, quality, and dedupe
  immune/                 Poison/trust checks and quarantine
  memory_quality/         Duplicate/weak detection and compaction recommendations
  internet_agent/         Read-only query pipeline and immune ingest
  models/                 Local model profile registry and health snapshots
  product_api/            Runtime/overview summaries and smoke payloads
  autonomy/               Mission planning and policy gating
  mcp/                    Tool server entrypoint
  tests/                  Focused and full suites
```

`omnix/` contains the separate sidecar package with its own README.

### What was added in latest backend waves

- Research ingestion V2 quality and dedupe:
  - claim quality filters, boilerplate/hype rejection, and duplicate protection.
- Read-only internet agent:
  - user-driven source plans, immune scan, and quarantined output handling.
- Memory quality tooling:
  - duplicate detection, weak-claim detection, recommendation-only compaction actions.
- Local model manager:
  - model profile registry, active model tracking, and health snapshots.
- Product runtime API layer:
  - overview/runtime summaries and smoke payload for future dashboard usage.

---

## Testing

### Full suite (recommended before changes)

```bash
CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q
```

### Focused phase-26..30 modules

```bash
CALIBRA_DRAIN_DISABLED=1 pytest -q \
  brain/tests/test_research_ingestion_quality.py \
  brain/tests/test_internet_agent.py \
  brain/tests/test_memory_quality.py \
  brain/tests/test_model_manager.py \
  brain/tests/test_product_api.py
```

### Notes

- `CALIBRA_DRAIN_DISABLED=1` is important for deterministic background behavior.
- The project convention is to add focused tests for each new module.

---

## Troubleshooting

- `No module named brain...`  
  Run from the repository root or ensure virtual environment is active.
- `RuntimeError: Hugging Face dependencies are missing`  
  Install `torch transformers` if you need local model features.
- Local model shows unavailable status  
  This is expected if transformers/weights are missing. Calibra remains safe and usable with mock organ.
- Tests hang in CI  
  Ensure `CALIBRA_DRAIN_DISABLED=1` is set.

---

## Current Verification Status

- Full suite passed on this branch with all implemented backend phases:
  - 947 tests passed with
  - `CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q`
- README and examples in this file are aligned to these entry points.
