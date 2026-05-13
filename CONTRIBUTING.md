# Contributing

## Development Mode

```bash
uv sync --extra dev
cd apps/desktop && npm ci && npm run build
cd ../..
uv run calibra
```

Tauri shell development:

```bash
cd apps/desktop-tauri
npm ci
npm run tauri dev
```

Linux Tauri development requires WebKitGTK 4.1 and librsvg development packages.

## Adding Brain Modules

- Put runtime code under `brain/` in the closest existing domain package.
- Keep shared contracts typed and small.
- Do not add heavyweight model dependencies to default install dependencies.
- Prefer local APIs and existing runtime abstractions over new top-level frameworks.

## Tests

Focused tests live under `brain/tests/`.

```bash
uv run --extra dev pytest brain/tests -q
```

For desktop packaging changes, also run:

```bash
cd apps/desktop && npm run build
cd ../desktop-tauri && npm run tauri -- info
```
