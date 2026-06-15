# Calibra — Contributor & Agent Guide

Guidance for working in this repository, for both humans and AI coding assistants.

## What this is

Calibra is a local Bayesian belief substrate and desktop runtime for LLMs. The
Python runtime lives in `brain/` (core belief layer, local API, MCP server, CLI)
and `omnix/`. The desktop shell is a Tauri 2 app with a Next.js frontend under
`apps/desktop` and `apps/desktop-tauri`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `brain/` | Core Python runtime: belief layer, FastAPI local API, MCP server, CLI |
| `omnix/` | Supporting Python package |
| `apps/desktop/` | Next.js frontend (exported and bundled into the runtime) |
| `apps/desktop-tauri/` | Tauri 2 desktop shell and sidecar packaging |
| `brain/tests/`, `omnix/tests/` | Test suites |
| `docs/` | Architecture, distribution, and design notes |
| `scripts/` | Build and release helpers |
| `experiments/` | Exploratory research scripts (not shipped) |

## Build, test, lint

```bash
# Sync dev environment
uv sync --extra dev

# Run the runtime from a local checkout
uv run calibra

# Tests
uv run pytest brain/tests omnix/tests -q

# Lint and format (config in pyproject.toml)
uvx ruff check .
uvx ruff format .
```

Desktop frontend / API loop:

```bash
cd apps/desktop && npm ci && npm run build
cd ../..
uv run calibra --no-browser   # then open http://localhost:7000
```

## Conventions

- Read a file before editing it.
- Keep changes scoped to what was asked.
- Place code in `brain/`, `omnix/`, `apps/`; tests in the matching `tests/`
  directory; helpers in `scripts/`; notes in `docs/`. Do not leave working
  files or one-off scripts in the repository root.
- Keep modules reasonably small and focused; prefer extending existing
  abstractions over introducing new top-level frameworks.
- Do not add heavyweight model dependencies to the default install set; gate
  them behind optional extras (`hf`, `topology`, etc.).
- Validate input at system boundaries.
- Never commit secrets, credentials, or `.env` files.
- Run tests and confirm the build succeeds before committing.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full development workflow.

## Commit conventions

- Commits are authored by Hg (gowdaharshith1998-lang) only.
- Do not add `Co-Authored-By:` trailers or attribute commits to any tool or
  agent. An assistant is a tool, not a co-author. Strip any trailer a template
  tries to inject before committing.
- Write clear, imperative commit subjects describing the change.
