<div align="center">

# Calibra

**A local Bayesian belief substrate and desktop runtime for language models.**

Calibra gives an LLM a persistent, calibrated *belief layer*: observations become
conjugate probability distributions, redundant beliefs are pruned by Bayesian Model
Reduction, answers are gated by calibrated uncertainty, and a graph memory consolidates
itself while you sleep — all running fully offline on your machine.

[![CI](https://github.com/gowdaharshith1998-lang/CALIBRA/actions/workflows/ci.yml/badge.svg)](https://github.com/gowdaharshith1998-lang/CALIBRA/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![Version](https://img.shields.io/badge/version-0.3.0-success)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey)
![Local-first](https://img.shields.io/badge/local--first-no%20telemetry-brightgreen)

[Download](#-download) · [How it works](#-how-it-works) · [Architecture](#-architecture) · [Quick start](#-developer-quick-start) · [API](#-local-http-api) · [MCP](#-mcp-integration) · [Roadmap](#-status--roadmap)

</div>

---

## ✨ Highlights

| | |
| --- | --- |
| 🧠 **Bayesian beliefs** | Every fact is a conjugate distribution (Gaussian / Normal-Inverse-Gamma, Dirichlet, or open-vocabulary embedding-clustered categorical) with confidence, surprise, and a confirm/contradict reliability track record. |
| 📉 **Bayesian Model Reduction** | Redundant beliefs are merged in closed form only when it lowers total network free energy — the model prunes itself. |
| 🎯 **Calibrated answers** | Queries return `KNOW` / `UNCERTAIN` / `UNKNOWN`, gated by confidence floors/ceilings, surprise, reliability, and split-conformal coverage. No confident hallucinations. |
| 🕸️ **Graph + quantum memory** | A typed node/edge graph with Benna-Fusi synaptic decay, plus a genuine complex-amplitude / Born-rule / unitary-evolution layer for interference-aware traversal. |
| 😴 **Sleep & consolidation** | When idle, Calibra replays episodes, re-scores beliefs, merges near-duplicates, and runs a dream pass to flag stale and contradicting memories. |
| ❓ **Active curiosity** | Ranks the questions worth asking by Expected Information Gain (expected KL divergence over hypothetical answers). |
| 🖥️ **Zero-setup desktop app** | A Tauri 2 shell bundles Ollama, an isolated Python runtime, and the UI. Double-click to run — no developer environment required. |
| 🔌 **MCP server** | Exposes the brain to Claude Code over stdio with 23 tools (observe, recall, consolidate, working memory, sleep, curiosity, and more). |
| 🔒 **Local-first** | Binds to loopback only. No auth, no cloud sync, no telemetry — the only outbound call is the optional update check. |

---

<details>
<summary><b>📑 Table of contents</b></summary>

- [Download](#-download)
- [How it works](#-how-it-works)
- [Architecture](#-architecture)
- [Startup sequence](#-startup-sequence)
- [The belief lifecycle](#-the-belief-lifecycle)
- [Memory architecture](#-memory-architecture)
- [Developer quick start](#-developer-quick-start)
- [Local HTTP API](#-local-http-api)
- [MCP integration](#-mcp-integration)
- [Built-in scrape tool](#-built-in-scrape-tool)
- [Configuration](#-configuration)
- [Project layout](#-project-layout)
- [Status & roadmap](#-status--roadmap)
- [Gotchas](#-gotchas)
- [Development & docs](#-development--docs)
- [License](#-license)

</details>

---

## 📦 Download

Latest release: **<https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest>**

| OS | Install |
| --- | --- |
| **macOS** (Apple Silicon) | Download the `.dmg`, open it, then right-click `Calibra.app` → **Open** on first launch. |
| **Windows** | Download the `.exe`, run it, then choose **More info → Run anyway** if SmartScreen appears. |
| **Linux** | Download the `.AppImage`, run `chmod +x Calibra*.AppImage`, then `./Calibra*.AppImage`. |

On first launch the desktop app starts a bundled Ollama, pulls the small default model
(`smollm2:360m`), starts the local Calibra API, and opens the UI against `localhost`.

> [!NOTE]
> macOS and Windows builds are currently **unsigned / unnotarized**, so Gatekeeper and
> SmartScreen will warn on first run. Only the Tauri auto-update artifacts are
> cryptographically signed (minisign).

---

## 🧩 How it works

Calibra is three things stacked together:

1. **A belief substrate** (`brain/core`) — a network of Bayesian beliefs that update on
   observation, propagate evidence to neighbors, prune themselves via Bayesian Model
   Reduction, and answer queries with calibrated uncertainty.
2. **A memory system** (`brain/graph_memory`, `brain/quantum_memory`, `brain/episodic`,
   `brain/working_memory`, `brain/sleep`) — graph, episodic, working, and associative
   memory that consolidate during idle "sleep" cycles.
3. **A local runtime & desktop shell** (`brain/local_api`, `brain/cli`, `apps/`) — a
   loopback FastAPI server, an MCP server for Claude Code, and a Tauri desktop app that
   bundles everything for one-click use.

Everything runs locally. Observation and recall use sentence-transformer embeddings
(`all-MiniLM-L6-v2`) and make **no LLM calls** on the hot path; generation is delegated to
a bundled Ollama model.

---

## 🏗️ Architecture

The shipped desktop app is a Tauri 2 shell that supervises two bundled sidecars and a
loopback API:

```mermaid
flowchart TB
    subgraph Shell["Tauri 2 desktop shell (Rust)"]
        WV["WebView<br/>localhost:7000"]
        WD["Memory watchdog<br/>Calibra 4096MB · Ollama 3072MB<br/>2s interval"]
        UP["Auto-updater<br/>minisign + latest.json"]
    end

    subgraph Sidecars["Bundled sidecars"]
        OL["Ollama server<br/>127.0.0.1:11434<br/>model: smollm2:360m"]
        PY["PyApp launcher<br/>uv-managed Python 3.12<br/>brain.cli:main"]
    end

    subgraph Runtime["Calibra runtime (Python)"]
        API["FastAPI local API<br/>127.0.0.1:7000<br/>loopback-only"]
        UI["Next.js UI<br/>static export"]
        BRAIN["brain/ belief substrate<br/>+ graph / quantum memory"]
    end

    WV --> API
    Shell --> OL
    Shell --> PY
    PY --> API
    API --> UI
    API --> BRAIN
    BRAIN -->|generation| OL
    WD -.guards.-> PY
    WD -.guards.-> OL
    UP -.polls.-> GH["GitHub Releases<br/>latest.json"]
```

```text
Calibra desktop app
  Tauri 2 shell (Rust)
    ├─ Ollama sidecar          → 127.0.0.1:11434  (bundled, v0.23.3, smollm2:360m)
    └─ PyApp launcher sidecar  → brain.cli:main
         └─ uv-managed Python 3.12 (PyApp, full isolation)
              └─ FastAPI local API → 127.0.0.1:7000  (loopback-only)
                   ├─ brain runtime modules (beliefs, memory, governance)
                   └─ exported Next.js UI mounted at /
```

---

## 🚀 Startup sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant T as Tauri shell
    participant O as Ollama (11434)
    participant C as Calibra launcher (7000)

    U->>T: Launch Calibra
    T->>O: spawn sidecar, wait /api/version (up to 60s)
    T->>O: pull smollm2:360m
    T->>C: spawn PyApp launcher (brain.cli:main)
    C->>C: pick_port(7000) + uvicorn build_app()
    C->>C: start memory watchdog (4096MB)
    T->>C: poll GET /health until 200 (up to 60s)
    T->>T: check GitHub latest.json for updates
    T->>U: open WebView at localhost:7000
    Note over T,C: On exit, the shell kills both sidecars
```

---

## 🧠 The belief lifecycle

A **belief** is a conjugate probability distribution over a single concept. Observations
drive a Bayesian update; the engine tracks how surprised it was, propagates evidence,
periodically prunes redundancy, and answers queries only as confidently as the math allows.

```mermaid
flowchart LR
    OBS["observe(hint, value)"] --> RT{"route by<br/>embedding similarity"}
    RT -->|"sim ≥ 0.85"| UPD["update existing belief"]
    RT -->|"sim ≥ 0.55"| SPR["spawn related belief"]
    RT -->|"otherwise"| SPI["spawn isolated belief"]

    UPD --> BU["Bayesian conjugate update<br/>surprise = -log p(obs)"]
    SPR --> BU
    SPI --> BU

    BU --> PROP["propagate evidence to<br/>type-matching neighbors (x0.2)"]
    PROP --> REL["update reliability<br/>confirm / contradict"]
    REL --> BMR{"every 10 obs<br/>and ≥ 50 beliefs?"}
    BMR -->|"yes"| SWEEP["BMR sweep:<br/>merge pair if ΔF &lt; -0.1"]
    BMR -->|"no"| Q["calibrated_query"]
    SWEEP --> Q
    Q --> KS["KNOW / UNCERTAIN / UNKNOWN<br/>+ split-conformal gate"]
    Q --> CUR["curiosity: rank unknowns by<br/>Expected Information Gain"]
```

<details>
<summary><b>The math, in one screen</b></summary>

- **Belief types** — Gaussian `(μ, τ=1/variance)`, optionally upgraded to Normal-Inverse-Gamma to track variance uncertainty; Dirichlet over fixed categories; or an open-vocabulary categorical that clusters new string observations by embedding cosine similarity (≥ 0.80 votes for an existing canonical value, else spawns a new one).
- **Update** — Gaussian: `τ' = τ + τ_evidence`, `μ' = (τ·μ + τ_evidence·x) / τ'`. Categorical: add evidence weight to the relevant Dirichlet `α`.
- **Surprise** — `-log p(obs | belief)` is the learning signal (for Gaussians, `0.5·τ·(x-μ)² - 0.5·log(τ/2π)`).
- **Confidence & reliability** — confidence `= τ/(τ+1)` (Gaussian); reliability `= (n_confirmed+1)/(n_confirmed+n_contradicted+2)`. Effective confidence used at query time is `confidence × reliability`.
- **Bayesian Model Reduction** — two beliefs merge only if `ΔF = F_after − F_before < −0.1`, where `F = KL(posterior ‖ prior) − mean log-likelihood` (plus a per-belief complexity tax). Merges are closed-form.
- **Calibration** — `calibrated_query` maps to `KNOW`/`UNCERTAIN`/`UNKNOWN` via a confidence floor (0.25) / ceiling (0.8) and a surprise threshold (2.0); a global split-conformal calibrator (fit on a holdout) downgrades confident-but-uncovered answers to `UNKNOWN`.
- **Curiosity** — Expected Information Gain is the likelihood-weighted expected `KL(updated ‖ current)` over candidate answers; the highest-EIG uncertain beliefs become questions worth asking.

</details>

---

## 🗃️ Memory architecture

Calibra runs **two complementary memory substrates** plus an idle-triggered consolidation
cycle:

```mermaid
flowchart TB
    subgraph Live["Belief runtime — SQLite (per scope: global.db / project.db)"]
        OBSV["observe / observe_text"] --> EXTR["regex extract (sync)<br/>+ LLM extraction queue (async)"]
        EXTR --> BN["Bayesian belief network"]
        BN --> RECALL["recall<br/>similarity x confidence x reliability"]
        BN --> ASSOC["recall_associative<br/>Hopfield pattern completion"]
    end

    subgraph Sleep["Idle sleep cycle (~5 min idle, or forced)"]
        EP["episodic clustering<br/>by time gaps"] --> RPL["replay: re-classify<br/>confirm / contradict / skip"]
        RPL --> CONS["consolidate: union-find<br/>merge near-duplicates ≥ 0.92"]
        CONS --> DRM["dream: flag stale beliefs<br/>and contradiction pairs"]
    end

    subgraph Graph["Context graph — in-memory (CalibraRuntime)"]
        GN["typed nodes (8 kinds)<br/>+ edges (12 relations)<br/>Benna-Fusi fast/slow decay"] --> TRAV["quantum spreading-activation<br/>traversal with interference"]
    end

    BN -. recent observations .-> EP
    BN -. context packets .-> Graph
    WM["working memory<br/>~7 items, half-life decay"] -. promote .-> BN
```

<details>
<summary><b>What each piece actually does</b></summary>

- **Belief network (authoritative)** — beliefs persist in per-scope SQLite (`global.db`, `project.db`) using a WAL schema with float16 embedding blobs. Recall ranks by `similarity × confidence × reliability`.
- **Working memory** — a bounded ~7-item store (Miller/Cowan) with exponential half-life activation decay (default 10 min); items can be promoted to long-term beliefs.
- **Episodic memory** — SQLite-backed; observations cluster into episodes by time gaps (300s–1800s, bridged by shared beliefs), emitting an episode per cluster of ≥ 3.
- **Associative recall** — a modern continuous Hopfield network does fixed-point pattern completion over MiniLM belief embeddings.
- **Graph + quantum layer** — a dependency-free typed graph (8 node kinds, 12 edge relations) with Benna-Fusi fast/slow synaptic decay. The quantum layer is **real numpy linear algebra**: normalized complex amplitude states, Born-rule probabilities, unitary `exp(-iHt)` evolution, and eigenprojector collapse, used to modulate traversal by constructive/destructive interference.
- **Sleep / replay / dream** — triggered when idle (~5 min) or via `sleep_force_replay`: replays recent episodes, re-scores beliefs, consolidates near-duplicates, and runs a deterministic dream pass over the graph to surface stale and contradicting nodes.

> The live belief runtime (SQLite) and the in-memory typed graph are **distinct**
> substrates: `observe`/`recall` operate on the belief network; the typed graph is built by
> `CalibraRuntime` for context packets.

</details>

---

## 🧑‍💻 Developer quick start

```bash
# Install from PyPI
python -m pip install calibra
calibra
```

From a local checkout:

```bash
uv sync
uv run calibra
```

Build the wheel:

```bash
uv build
python -m pip install dist/calibra-0.3.0-py3-none-any.whl
calibra
```

Frontend + API loop:

```bash
cd apps/desktop && npm ci && npm run build
cd ../..
uv run calibra --no-browser
# open http://localhost:7000
```

---

## 🔗 Local HTTP API

The runtime serves a FastAPI app on `127.0.0.1:7000`. By default it is **loopback-only**:
non-local clients get `403`. The UI and all tools talk to these endpoints.

<details>
<summary><b>Endpoint reference</b></summary>

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe (the gate the Tauri shell polls). |
| `GET` | `/readiness` | Deeper readiness: syncs the active model and checks the model catalog. |
| `POST` | `/chat` | Main chat — modes `raw` / `graph` / `synth` / skill-assisted, optional web + tools, faithfulness-gated memory writes. |
| `POST` | `/synth` | Synthesis chat (forces `mode=synth`). |
| `GET` | `/memory/summary` | Model status + graph summary + tool count. |
| `POST` | `/memory/remember` | Store free text into graph memory. |
| `GET` | `/memory/{id}` | Fetch a memory node by id. |
| `POST` | `/memory/ingest-text` | Ingest a titled text document. |
| `POST` | `/memory/ingest-file` | Ingest a file by path. |
| `WS` | `/ws/memory` | Live memory graph stream — initial snapshot then heartbeat deltas. |
| `GET` | `/models` · `/models/catalog` | List / full catalog (Ollama metadata + per-model RAM/VRAM/CPU). |
| `POST` | `/models/pull` · `/models/activate` · `/models/unload` | Manage models (provider-gated). |
| `POST` | `/agents/detect` | Detect the agent framework of a GitHub repo (LangGraph / AutoGen / CrewAI / …). |
| `POST` | `/automation/run` · `GET` `/automation/jobs` | Run an automation goal / list recorded jobs. |
| `GET` | `/learning/status` · `POST` `/learning/export-dataset` · `/learning/adapter-dry-run` · `GET` `/learning/evals` | Learning introspection, dataset export, LoRA dry-run. |
| `GET` | `/security/status` · `POST` `/security/scan` | Policy posture / scan a source file (safe-mode gated). |
| `GET` `POST` | `/settings` | Read / update runtime settings (providers, safe mode, training, telemetry). |
| `GET` | `/skills` · `/skills/metrics` · `POST` `/skills/install` · `/skills/teach` | Skill registry, real invocation metrics, install, teach. |

</details>

---

## 🔌 MCP integration

Calibra ships a [Model Context Protocol](https://modelcontextprotocol.io) server so Claude
Code (or any MCP client) can read and write the brain directly. It runs over stdio via
`python -m brain.mcp.server` and is wired in [`.mcp.json`](.mcp.json).

```mermaid
flowchart LR
    CC["Claude Code<br/>(MCP client)"] -->|stdio| SRV["FastMCP server 'calibra'"]
    SRV --> TOOLS["23 tools"]
    TOOLS --> STORE["per-scope SQLite<br/>global.db + project.db"]
    SRV --> DRAIN["background drainer<br/>LLM extraction · consolidate · sleep · curiosity"]
```

<details>
<summary><b>The 23 MCP tools</b></summary>

| Tool | What it does |
| --- | --- |
| `observe` / `observe_global` | Record a structured observation into the project (or global) brain. |
| `observe_text` | Regex-extract synchronously and queue the text for async LLM extraction. |
| `query` | Calibrated query → state / confidence / surprise / free energy / reasoning. |
| `recall` | Top-K beliefs ranked by `similarity × confidence × reliability`. |
| `recall_associative` | Hopfield pattern-completion recall. |
| `recall_agent` | Rank `.claude` agents for a task from the global brain. |
| `list_beliefs` | List beliefs in a scope by confidence. |
| `forget` | Delete a belief and its edges. |
| `consolidate` | Union-find merge of near-duplicate beliefs in a scope. |
| `feedback` | Record confirm/contradict feedback (audited to `feedback.log`). |
| `status` | Brain stats — counts, mean confidence/reliability, queue depth. |
| `drain_queue` | Synchronously drain pending extraction items. |
| `working_memory_add` / `_list` / `_consolidate` | Manage and promote short-term working memory. |
| `episodes_list` / `episodes_recall` | List / substring-search episodic memories. |
| `sleep_status` / `sleep_force_replay` | Inspect or trigger a sleep/replay cycle. |
| `curiosity_top_k` / `curiosity_answer` | Highest-EIG open questions; record an answer and re-ingest it. |

> The "eight tools" wording in some older docs/tests is stale — the server registers **23**.

</details>

---

## 🌐 Built-in scrape tool

Calibra includes a `scrape` tool for web-enabled chat and graph-memory ingestion.

Default local mode uses Scrapling (with a DuckDuckGo fallback):

```bash
CALIBRA_SCRAPE_PROVIDER=scrapling calibra
```

Firecrawl can be selected with a hosted API key or a self-hosted endpoint:

```bash
CALIBRA_SCRAPE_PROVIDER=firecrawl FIRECRAWL_API_KEY=fc-YOUR_API_KEY calibra
CALIBRA_SCRAPE_PROVIDER=firecrawl FIRECRAWL_BASE_URL=http://localhost:3002 calibra
```

If `FIRECRAWL_API_KEY` or `FIRECRAWL_BASE_URL` is set, Calibra prefers Firecrawl
automatically; if Firecrawl fails and no provider was explicitly requested, it falls back
to Scrapling. Extracted text is capped per provider (5000 chars Scrapling, 3500 DuckDuckGo,
6000 Firecrawl).

---

## ⚙️ Configuration

<details>
<summary><b>CLI flags (<code>calibra</code>)</b></summary>

| Flag | Default | Purpose |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Host interface for the local API. |
| `--port` | `7000` | Preferred port (auto-falls-back if taken). |
| `--no-browser` | off | Do not open a browser after startup. |
| `--log-level` | `info` | `critical` / `error` / `warning` / `info` / `debug` / `trace`. |
| `--memory-limit-mb` | `4096` | RSS watchdog limit for the process tree (`0` disables). |
| `--watchdog-interval-s` | `2.0` | Watchdog poll interval. |
| `--no-heartbeat` | off | Disable the live memory-graph stream. |

</details>

<details>
<summary><b>Environment variables</b></summary>

| Variable | Purpose |
| --- | --- |
| `CALIBRA_SCRAPE_PROVIDER` | `scrapling` (default) or `firecrawl`. |
| `FIRECRAWL_API_KEY` | Hosted Firecrawl key (auto-selects Firecrawl). |
| `FIRECRAWL_BASE_URL` | Self-hosted Firecrawl endpoint (default `https://api.firecrawl.dev`). |
| `CALIBRA_GLOBAL_DIR` | Global brain dir (default `~/.calibra`). |
| `MCP_PROJECT_DIR` | Project brain dir (default `<cwd>/.calibra`). |
| `CALIBRA_EXTRACTOR` | Async extractor: `claude_code` (default), `noop`, `mock`. |
| `CALIBRA_DRAIN_DISABLED` | Set to `1` to disable the background extraction drainer. |
| `CALIBRA_DRAIN_INTERVAL_SECONDS` | Drainer poll interval (default 30). |
| `CALIBRA_USE_LOCAL_MODEL` | Prefer the bundled local model for the chat REPL. |

</details>

---

## 🗂️ Project layout

| Path | What lives there |
| --- | --- |
| `brain/core/` | Belief atoms, network, inference, BMR, calibration, conformal, curiosity. |
| `brain/graph_memory/` · `brain/quantum_memory/` | Typed graph memory and the complex-amplitude/quantum layer. |
| `brain/episodic/` · `brain/working_memory/` · `brain/sleep/` · `brain/dream/` | Episodic/working memory and the consolidation cycle. |
| `brain/local_api/` | The FastAPI loopback server and route modules. |
| `brain/mcp/` | The MCP server, tools, and SQLite-backed brain store. |
| `brain/cli.py` | The `calibra` console-script entry point. |
| `omnix/` | Supporting runtime package. |
| `apps/desktop/` | Next.js UI (static export, bundled into the runtime). |
| `apps/desktop-tauri/` | Tauri 2 desktop shell and sidecar packaging. |
| `docs/` | Architecture, distribution, design, and research notes. |
| `benchmarks/` · `experiments/` · `scripts/` | Evaluation harnesses, exploratory scripts, build helpers. |

---

## 🧭 Status & roadmap

Calibra is **alpha** software and aims to be honest about what is real versus stubbed.

| Area | Status |
| --- | --- |
| Bayesian beliefs, BMR, calibration, conformal gating | ✅ Implemented & tested |
| Graph / quantum memory, sleep / replay / consolidation | ✅ Implemented & tested |
| MCP server (23 tools) + per-scope SQLite | ✅ Implemented & tested |
| Desktop app (Tauri + Ollama + PyApp), signed auto-update | ✅ Shipping |
| Real per-token model confidence | ⏳ Blocked on Ollama logprobs support — deferred to v0.3.1 ([investigation](docs/CONFIDENCE_SIGNAL_INVESTIGATION.md)) |
| AgentDB semantic index for graph memory | ⏳ Adapter shell only — wiring deferred to v0.3.1 ([design](docs/AGENTDB_INTEGRATION_DESIGN.md)) |
| Autonomy / "life loop" | ⚠️ **Plan-only** — the planner proposes risk-gated actions; nothing executes automatically. |
| LoRA adapter training | ⚠️ Dry-run only via the API. |

Test posture on the current head: **973 passed / 0 failed / 4 skipped**.
See the [Changelog](CHANGELOG.md) for the full release history.

---

## 🪲 Gotchas

- First launch is slower: PyApp bootstraps Python and Ollama pulls `smollm2:360m`.
- macOS/Windows builds are unsigned — use right-click → Open (macOS) or More info → Run anyway (Windows).
- The desktop runtime enforces memory budgets: 4096 MB for Calibra and 3072 MB for app-owned Ollama; a breach kills the sidecar and exits the app.
- Calibra binds to `localhost` only. There is no telemetry, auth, or cloud sync — the only outbound call is the auto-update check against GitHub Releases `latest.json`.
- Async LLM extraction (`observe_text`) requires the `claude` CLI on `PATH`; otherwise the queue accumulates and is processed only when you `drain_queue` with an extractor configured.

---

## 🛠️ Development & docs

- [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md) · [Agent/contributor guide](CLAUDE.md)
- [Desktop distribution notes](docs/DESKTOP_DISTRIBUTION.md) · [Auto-update](docs/AUTO_UPDATE.md) · [Memory graph](docs/MEMORY_GRAPH.md)
- [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md)

```bash
uv sync --extra dev
uv run pytest brain/tests omnix/tests -q
uvx ruff check .
uvx ruff format .
```

---

## 📄 License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
