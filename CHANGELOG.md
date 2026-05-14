# Changelog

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
