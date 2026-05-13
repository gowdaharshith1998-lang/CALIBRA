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
