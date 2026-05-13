# Changelog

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
