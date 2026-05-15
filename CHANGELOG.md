# Changelog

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
