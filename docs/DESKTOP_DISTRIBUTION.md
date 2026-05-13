# Desktop Distribution

Calibra v0.1 ships from GitHub Releases only.

## Runtime Shape

```text
Tauri app
  ├─ ollama sidecar -> localhost:11434
  └─ calibra-launcher sidecar
       └─ PyApp -> uv -> Python 3.12 -> brain.cli -> localhost:7000
```

The FastAPI app serves both JSON APIs and the exported Next.js UI.

## Production Runtime Guardrails

The desktop shell owns the runtime sidecars and applies these v0.1 production defaults:

- Calibra API memory budget: 1536 MB RSS across the launcher process tree.
- Ollama memory budget: 3072 MB RSS across the Ollama process tree when Calibra owns the sidecar.
- Watchdog interval: 2 seconds.
- Ollama concurrency caps: `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_NUM_PARALLEL=1`.
- Crash policy: if Calibra or app-owned Ollama exits unexpectedly, the desktop shell exits with a non-zero code instead of leaving a dead UI.
- Shutdown policy: app exit marks the runtime as shutting down, then kills the Calibra and Ollama sidecars.

The Python CLI also enforces its own Calibra API memory budget with `--memory-limit-mb` and `--watchdog-interval-s`. Set `--memory-limit-mb 0` to disable the Python guard during local diagnostics only.

## Local Build

```bash
cd apps/desktop
npm ci
npm run build

cd ../..
uv build

cd apps/desktop-tauri
npm ci
npm run tauri build
```

## Release Build

Tags matching `v*` run `.github/workflows/build.yml`. The workflow builds the wheel, builds the PyApp launcher, prepares Ollama sidecars, builds Tauri bundles for the target matrix, uploads artifacts, and creates a draft GitHub Release.
