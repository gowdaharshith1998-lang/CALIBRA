# Changelog

## v0.3.0

The "make it live" release. Six previously-stubbed surfaces are now wired to real data, with two explicit deferrals: real per-token model confidence depends on Ollama API capability that isn't there yet, and the full AgentDB integration is deferred to v0.3.1 with the adapter surface shipped in v0.3.0.

- **Skills instrumentation is real.** New `skill_invocations` SQLite table records every skill call with timestamp, duration_ms, outcome (`success` / `error` / `blocked`) and error type. New `/skills/metrics` endpoint serves per-skill stats and a 24h summary with `Vary: Accept` + `Cache-Control: no-store, private`. The Skills page now shows real Invocations / Success Rate / Avg Duration per skill, the v0.2.1-removed Recent Executions card is back driven by real data, and skills that have never been invoked render `Never invoked` instead of fake values. The recorder is fail-soft — instrumentation failures log to stderr and never break the chat path. Tests: 7 new in `test_skill_invocations.py`; existing `test_skill_runtime.py` gained an `isolated_recorder` fixture so tests no longer touch `~/.calibra/calibra.sqlite`.
- **Agents detect endpoint is real.** New `POST /agents/detect` fetches a GitHub repository via raw.githubusercontent.com (main → master fallback), parses `requirements.txt`, `pyproject.toml`, `setup.py`/`setup.cfg`, `Pipfile`, README, plus up to 10 top-level Python files, and detects LangGraph / AutoGen / CrewAI / OpenAI Agents / LlamaIndex via regex. Returns framework, agent_type (Single vs Multi based on `class \w*Agent`), language (Python / TypeScript / Go / Rust by priority, not naive ext-count tie-break), confidence (capped at 0.95 — never 1.0), evidence list (file + match), and per-row compatibility. Honest 504 on scan timeout, 400 on invalid URL, Unknown + 0.0 confidence on private/missing repos. Agents > Import tab replaced its v0.2.1 honest empty state with a real Scan flow: input gated on `https://github.com/owner/repo` regex, Scan button calls the endpoint, results render with a real ProgressBar tied to the actual confidence value (not a hardcoded 95%), and Continue is gated on confidence ≥ 0.4. Tests: 8 new in `test_agents_detector.py`, covering URL validation, mocked LangGraph / CrewAI / AutoGen multi-agent repos, repo-not-found, endpoint 400 + happy path.
- **Per-model RAM/VRAM/CPU is real.** New `brain/models/resources.py` hits Ollama's `/api/ps`, attributes `vram_mb = size_vram / 1024 / 1024` and `ram_mb = (size - size_vram) / 1024 / 1024`, and pairs them with psutil-derived CPU% on the ollama process. Non-Ollama models (hf / gguf) return `None` honestly — no per-process attribution is available without invasive instrumentation. 5s TTL cache per-model. The Models page right rail now has a Resources section with RAM / VRAM / CPU rows and an "Updated Xs ago" stamp. Tests: 6 new in `test_model_resources.py` covering loaded / unloaded / non-Ollama / unreachable / cache TTL / provider-fallback.
- **Real per-token model confidence is BLOCKED at Ollama API capability.** Probed Ollama `0.20.7` against `/api/generate` and `/api/chat` with `logprobs: true, top_logprobs: 3` options; response contains none of `logprobs`, `top_logprobs`, `token_logprobs`, `eval_metadata`, `tokens`, or `logit_bias`. Documented in `docs/CONFIDENCE_SIGNAL_INVESTIGATION.md` with three viable v0.3.1 paths (switch to llama.cpp server, embed llama-cpp-python for the calibration-only loader, or wait for ollama/ollama#2415). v0.2.0 proxy (`brain/core/calibration.py` + `brain/data/calibration_holdout_v1.jsonl`) remains in place. No backend math was touched.
- **AgentDB adapter shell shipped; integration is v0.3.1.** New `brain/graph_memory/agentdb_adapter.py` exposes `is_available() -> False` and stubs `index_belief` / `search_similar` to `NotImplementedError`. Design doc at `docs/AGENTDB_INTEGRATION_DESIGN.md` covers what AgentDB adds beyond the SQLite graph (HNSW-indexed embedding retrieval as a secondary index), where it slots in (`Graph.insert_node` + recall path, not replacement), five open design questions for Hg (process model, embedding dim, replication, fallback, eager-vs-lazy embedding), and a 5-day v0.3.1 estimate. No AgentDB dependency was added.
- **Test contamination state.** Full sweep on v0.3.0 head: 973 passed / 0 failed / 4 skipped. The 4 skipped are the same `pytest.importorskip` skips from v0.2.2. The v0.2.0 "70-failing-in-bulk" symptom does not reproduce against this head; documented in `docs/TEST_CONTAMINATION_INVESTIGATION.md` along with a note on where module-level singletons live if `pytest-randomly` is added later.

### Test posture
- Targeted backend suite: 141 passed (unchanged from v0.2.0 / v0.2.1 / v0.2.2 baseline).
- Full sweep: 973 passed / 0 failed / 4 skipped (+23 over v0.2.2 from the new tests above).
- Frontend `next build` clean.

### Known limitations carried over
- Real per-token model confidence: depends on logprobs support in the underlying inference backend. Documented + scheduled for v0.3.1.
- AgentDB graph memory integration: adapter shell only in v0.3.0; v0.3.1 wires the real client per the design doc.

## v0.2.2

Cleanup pass after v0.2.1 QA. Nothing in v0.2.1 is reverted; this is purely additive.

- Cosmograph "Table already exists" console flood eliminated on the Memory page. The 10Hz heartbeat now skips pure attribute-only deltas (staleness/activation drift with no topology change) so the duckdb-backed `t_cosmograph_points` table is no longer rebuilt every tick. Constants and click callback also stabilised so `react.memo` can skip identity-only re-renders. Fix path was Option C (stable array identity); imperative ref API was not needed. Canvas still renders correctly.
- Browser-based dev/QA tooling can now use the desktop frontend without HTTP-cache shadowing. The dual-mode shim routes (`/models`, `/skills`, `/settings`) now emit `Vary: Accept` and `Cache-Control: no-store, private`, so a `fetch(...)` with `Accept: application/json` no longer returns a cached HTML body. Tauri unaffected (custom protocol, no HTTP cache).
- Three pre-existing test failures repaired:
  - 2 `mcp` import failures (`test_feedback_mcp_tool_registered`, `test_build_server_registers_all_eight_tools`) now `pytest.importorskip("mcp", reason=...)` inside the test bodies, so the optional MCP runtime can be absent without breaking CI signal.
  - `test_research_mission_returns_allowed_and_approval_decisions` (broken since commit 3a755ce when `scrape` entered the auto-allowed registry) updated in place to expect the current behaviour: research plans now produce three auto-allowed actions and zero approval requests. The approval path is exercised by `test_approval_request_created_for_high_risk_action`.

### Test posture
- Targeted backend suite: 141 passed (unchanged from v0.2.0/v0.2.1 baseline).
- Full sweep: 950 passed / 0 failed / 4 skipped (was 949 passed / 3 failed / 2 skipped pre-v0.2.2).
- Frontend typecheck and `next build` clean.

### What's still out of scope
- AgentDB integration for graph memory (v0.3 territory).
- Real backend skill instrumentation for the Skills page metrics.
- The 70-failing-in-bulk regression contamination from v0.2.0 was not bisected here either; it's separate from the 3 deterministic failures fixed in this release.

## v0.2.1

Desktop UI is honest now. Every page Hg surfaced bugs on from the v0.1.3 screencast is fixed in place — nothing punted, no fake-data placeholders left behind.

- Memory Graph renders again. Cosmograph v2 requires `pointIndexBy` alongside `pointIdBy`; provide a sequential numeric index on each point and matching `linkSourceIndexBy` / `linkTargetIndexBy`. Removed `simulationDecay={POSITIVE_INFINITY}` and the remount-forcing `key={paused?...}` so layout settles and pause/resume keeps point positions.
- Chat layout reversed. Input is sticky to the bottom, conversation history fills the middle and auto-scrolls on new messages, quick actions collapse to a single row above the composer. The always-on Calibra Console / Response Log split and its static slash-command output block are gone.
- Single runtime status source. New `RuntimeStatusProvider` polls `/health` + `/readiness` every 2s. Sidebar's "LOCAL RUNTIME / Graph Engine Active" row and Topbar's status badge consume the same context, so indicators stop disagreeing across pages. Offline detection within ~6s, recovery within one poll.
- Operator framing removed. No backend profile schema exists; replaced "Alex Operator" widget and Settings → Account fake form with the honest single sentence the brief specifies.
- Skills page fabricated metrics deleted. "Top Performing Skills" 89/88/77 percentages, "Skill Activity" bars, "Recent Executions" with fake `Nm ago` labels, "Success Rate %", "Executions by Category" all driven by `40 + triggers*12 + description.length` — removed. Only Total / Active skill counts and the real skill grid remain.
- 4 decorative GraphPreview widgets gone. Same hardcoded 8-node SVG was rendered on Skills, Agents > Overview, Agents > Library, and Chat right rail. Component deleted, all four sites and the orphan `KnowledgeGraph` along with their dead CSS removed. Chat Memory card now shows real Nodes / Memories / Last update.
- Agents Import auto-detection gated. Hardcoded "Framework: LangGraph / Confidence: 95%" preview and four green "Compatible" badges removed; replaced with an honest empty state until a real `/agents/detect` endpoint exists.
- Chat turns no longer pollute the agents registry. `_tool_note` stopped calling `runtime.record_job()` — a single "what is agi" chat had been surfacing as five separate agent entities. `/automation/run` is still the intentional path.
- Telemetry split out of the reply. New `ChatResponse.telemetry` field (`tool_plan`, `facts_used`, `verifier`, `notes`, `unverified`, `faithfulness_score`). Visible reply contains only the answer text; the planner output, fact list, and verifier status sit behind a "Details" disclosure.
- `evidence/KNOW` promotion gated by `faithfulness_eval`. `_remember_turn` now scores the answer against the actual grounding facts; below threshold (0.4) the inserted evidence + claim nodes are stamped `metadata['knowledge_state'] = 'UNCERTAIN'` so the heartbeat snapshot can't promote them. UI shows a yellow caution banner above unverified replies.
- Models page reconciled. `_as_payload` forwards `manifest.quantization`; Ollama provider entries are enriched at endpoint time via `http://127.0.0.1:11434/api/show` (cached per-process), so `ollama:smollm2:360m` now reports `quantization='F16'` and `context=8192` instead of "Unknown". Header copy is "Catalog: N | Installed: M | Active: K". Unknown RAM / VRAM / CPU rows removed.
- Governance Health donut replaced with a four-row policy posture checklist (Local-only mode, Safe mode, Raw parameter writes disabled, Training disabled, plus Recent blocks). The previous "96%" came from a backwards formula and no real metric.
- Command palette badge removed. The `Cmd-K` chip was decorative — no keydown listener anywhere. The Topbar form still routes typed text to `/chat?q=...`; just relabeled as "Type a question to send to chat..." and the orphan `components/ui/Command.tsx` deleted.

### Test posture
- v0.2.0 collected 952 tests; v0.2.1 collects 954 — no decrease.
- Targeted backend suite (BMR, conformal, calibration, quantum_memory, EIG, eval gates, reward-hacking detectors): 141 passed.
- Three failing tests in the bulk run are pre-existing: two are `ModuleNotFoundError: No module named 'mcp'` (missing optional MCP runtime), one is `test_research_mission_returns_allowed_and_approval_decisions` (broke when the `scrape` tool entered the auto-allowed registry in commit 3a755ce, before v0.2.1 work started).

### Known limitations carried over
- Conformal calibration confidence proxy from v0.2.0 still derives from f1 / contains / length, not a real model confidence signal.
- The pre-existing 70-failing-in-bulk regression contamination from v0.2.0 was not bisected as part of this release.
- RAM / VRAM / CPU per-model attribution is not implemented (requires per-process tracking work); fields are hidden rather than faked.

## v0.2.0

- Wired Bayesian Model Reduction into `HierarchicalNetwork.observe` so belief reduction is a production path instead of an orphaned algorithm.
- Replaced the LoCoMo drain cap with `--drain-cap` and unlimited-by-default runner behavior; full rerun remains deferred pending API budget.
- Replaced curiosity interference constants with ablation-backed modulation modes and kept the winning no-modulation default on the current 30-case fixture.
- Made `brain/quantum_memory/` real complex-amplitude math: Born probabilities, projective collapse, Schrodinger evolution, continuous-time quantum walk, and collapsed context selection.
- Wired split conformal calibration into the calibration gate from a real 500-row LoCoMo-derived holdout, with empirical alpha=0.1 coverage in band on that holdout proxy.
- Replaced regex evaluators with real evaluators: SelfCheckGPT-style hallucination scoring, NLI-based faithfulness scoring, and a reward-hacking detector ensemble.
- Replaced heuristic curiosity scoring with proper expected information gain.
- Updated release docs to match the implemented conservative v0.2.0 cut; Phase 6/9/10/11/12/13 remain deferred.

## v0.1.3

- Verify auto-update path end-to-end from v0.1.2. No functional changes.

## v0.1.2

- Enabled Tauri 2 auto-update checks against GitHub Releases with minisign updater artifacts and generated `latest.json`.
- Added a 10Hz heartbeat daemon and `/ws/memory` stream for live memory graph snapshots and deltas.
- Added Benna-Fusi fast/slow edge dynamics so graph links evolve instead of staying static.
- Replaced the memory page with a Cosmograph-powered live graph plus a WebGL fallback memory list.
- Known caveats: macOS Gatekeeper and Windows SmartScreen/UAC warnings remain until later code signing/notarization work; Linux AppImage updates depend on signed AppImage artifacts being present in the release.

## v0.1.1

- Added a Calibra API memory watchdog with CLI flags for memory limit and check interval.
- Added Tauri-side process-tree memory monitoring for Calibra and app-owned Ollama sidecars.
- Added bounded Ollama sidecar defaults for loaded models and parallel requests.
- Added fail-fast sidecar termination handling so the desktop shell does not leave a dead UI running.

## v0.1.0

- Added `calibra` as the canonical Python entry point.
- Migrated Python packaging to uv with a committed `uv.lock`.
- Exported the Next.js desktop UI and mounted it from FastAPI at `/`.
- Added PyApp launcher support for one-file Python bootstrapping.
- Added Tauri 2 sidecar orchestration for Ollama and the Calibra launcher.
- Added GitHub Actions release workflow for Linux, macOS, Windows, wheel, and source artifacts.

Known v0.1 limitations:

- Builds are unsigned and not notarized.
- No auto-updater.
- First launch requires Python/Ollama/model bootstrap work.
- Current Linux local verification is blocked on this Fedora machine until WebKitGTK 4.1 and librsvg development packages are installed.
