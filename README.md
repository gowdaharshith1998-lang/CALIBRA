# Calibra

Calibra is a local cognitive substrate for language models: a Python runtime belief layer with Bayesian Model Reduction, calibrated uncertainty, graph memory, active-inference loops, and a desktop shell for running it without developer setup.

## Download

Latest release: <https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest>

| OS | Install |
| --- | --- |
| macOS Apple Silicon | Download the `.dmg`, open it, then right-click `Calibra.app` and choose Open on first launch. |
| Linux | Download the `.AppImage`, run `chmod +x Calibra*.AppImage`, then `./Calibra*.AppImage`. |
| Windows | Download the `.exe`, run it, then choose More info -> Run anyway if SmartScreen appears. |

The desktop app starts Ollama, pulls the small default model on first run, starts the local Calibra API, and opens the UI against `localhost`.

v0.3.0 wires six previously-stubbed surfaces to real data: skill invocations are recorded to a SQLite table and surfaced via `/skills/metrics`; `POST /agents/detect` does real GitHub manifest parsing with framework + language detection and confidence capped at 0.95; per-model RAM/VRAM/CPU come from Ollama `/api/ps` + psutil. Real per-token model confidence is blocked on Ollama API support (see `docs/CONFIDENCE_SIGNAL_INVESTIGATION.md`); AgentDB integration ships as an adapter shell with full integration deferred to v0.3.1.

v0.2.2 is a small cleanup pass after v0.2.1 QA: the Cosmograph console flood on the Memory page is gone, browser-based dev/QA can load the Models page without HTTP-cache shadowing, and three pre-existing test failures are repaired or cleanly skipped. Nothing in v0.2.1 is reverted.

v0.2.1 fixes the desktop UI without touching the v0.2.0 backend math: Cosmograph memory graph renders, chat layout is conventional (input bottom, history above), runtime status comes from a single source, and every fake-data widget the v0.1.3 screencast surfaced has been replaced with real data or an honest empty state.

v0.2.0 keeps the signed auto-update path introduced in v0.1.2 and adds the conservative "make it real" backend cut: BMR in production, real evaluators, proper EIG, conformal gating, and real quantum-memory math.

The memory page is live: beliefs pulse, edges thicken, and replay/decay dynamics stream over the local WebSocket from the brain runtime.

## Developer Quick Start

```bash
python -m pip install calibra
calibra
```

From a local checkout:

```bash
uv sync
uv run calibra
```

Wheel path:

```bash
uv build
python -m pip install dist/calibra-0.3.0-py3-none-any.whl
calibra
```

Frontend/API loop:

```bash
cd apps/desktop && npm ci && npm run build
cd ../..
uv run calibra --no-browser
open http://localhost:7000
```

## Built-in Scrape Tool

Calibra includes a built-in `scrape` tool for web-enabled chat and graph memory ingestion.

Default local mode uses Scrapling:

```bash
CALIBRA_SCRAPE_PROVIDER=scrapling calibra
```

Firecrawl can be selected when you have a hosted API key or a self-hosted Firecrawl endpoint:

```bash
CALIBRA_SCRAPE_PROVIDER=firecrawl FIRECRAWL_API_KEY=fc-YOUR_API_KEY calibra
CALIBRA_SCRAPE_PROVIDER=firecrawl FIRECRAWL_BASE_URL=http://localhost:3002 calibra
```

If `FIRECRAWL_API_KEY` or `FIRECRAWL_BASE_URL` is set, Calibra will prefer Firecrawl automatically. If Firecrawl fails and no provider was explicitly requested, Calibra falls back to Scrapling.

## Gotchas

- macOS v0.1 builds are unsigned and not notarized. Use right-click -> Open for first launch.
- Windows v0.1 builds are unsigned. SmartScreen may require More info -> Run anyway.
- First launch can take longer because PyApp bootstraps Python and Ollama pulls `smollm2:360m`.
- The desktop runtime enforces default memory budgets: 4096 MB for Calibra and 3072 MB for app-owned Ollama.
- Calibra binds to localhost only in v0.1. There is no telemetry, auth, or cloud sync.
- Auto-update checks only the GitHub Releases `latest.json` endpoint at startup.

## Architecture

```text
Calibra desktop app
  Tauri 2 shell
    ├─ Ollama sidecar on 127.0.0.1:11434
    └─ PyApp launcher sidecar
         └─ uv-managed Python 3.12 runtime
              └─ brain.cli
                   └─ FastAPI local API on 127.0.0.1:7000
                        ├─ brain runtime modules
                        └─ exported Next.js UI mounted at /
```

## Development Docs

- [Desktop distribution notes](docs/DESKTOP_DISTRIBUTION.md)
- [Auto-update](docs/AUTO_UPDATE.md)
- [Memory graph](docs/MEMORY_GRAPH.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## License

Apache License 2.0. See [LICENSE](LICENSE).
