# Calibra v0.1.2 Release Verification Log

Date: 2026-05-13

## Phase 1: Signing Key Protection

Status: passed.

Evidence commands:

```bash
test -f ~/.calibra-updater-key
test -f ~/.calibra-updater-key.password
test -f ~/.calibra-updater-key.pub
sha256sum ~/.calibra-updater-key ~/.calibra-updater-key.password ~/.calibra-updater-key.pub
gh secret list | rg TAURI_SIGNING
```

Hashes:

```text
42d77b1e29866fda0fd9922db249291ea63aa4cbee6033515c6a9c5cfb10bdc6  /home/harsh/.calibra-updater-key
7b72c57a89e559412c4cd176e72b231ef2e057ccd8a1cfdf46b92178e8f286cf  /home/harsh/.calibra-updater-key.password
9c3458e5b781dd37c3100a30870e8011a527221852dd599611398dc9b084a18f  /home/harsh/.calibra-updater-key.pub
```

GitHub secrets confirmed:

```text
TAURI_SIGNING_PRIVATE_KEY
TAURI_SIGNING_PRIVATE_KEY_PASSWORD
```

## Phase 2: Local Verification

Status: passed.

Evidence commands:

```bash
uv build
uv run calibra --no-browser --port 7050
curl -sS http://127.0.0.1:7050/health
curl -sS http://127.0.0.1:7050/memory | head -200
uv run python /tmp/ws_test.py
cd apps/desktop && npm run build && ls -la out/memory.html
```

Observed results:

```text
Successfully built dist/calibra-0.1.2.tar.gz
Successfully built dist/calibra-0.1.2-py3-none-any.whl
{"status":"ok","checks":["runtime"],"services":{"local_api":"running"}}
snapshot received: 0 nodes, 0 edges
delta 1: tick=51, nodes=0
delta 2: tick=52, nodes=0
delta 3: tick=53, nodes=0
out/memory.html
```

Focused regression checks:

```bash
uv run pytest brain/tests/test_edge_dynamics.py brain/tests/test_heartbeat.py brain/tests/test_memory_stream.py brain/tests/test_generate_updater_manifest.py
cd apps/desktop && npm run lint
cd apps/desktop-tauri/src-tauri && cargo fmt --check
```

Observed results:

```text
6 passed
No ESLint warnings or errors
cargo fmt --check passed
```

Local `cargo check` could not be completed on the Lenovo because the system WebKitGTK development packages are not installed:

```text
The system library `javascriptcoregtk-4.1` required by crate `javascriptcore-rs-sys` was not found.
```

CI is the compile gate for Tauri/WebKitGTK.

## Phase 3: RC CI Signing And Manifest

Status: passed for `v0.1.2-rc3`.

Evidence commands:

```bash
git tag v0.1.2-rc3
git push origin v0.1.2-rc3
gh run watch 25826786025 --exit-status
gh run view 25826786025 --json jobs --jq '.jobs[] | {name, conclusion}'
gh release view v0.1.2-rc3 --json assets,isDraft,isPrerelease --jq '{isDraft,isPrerelease,assets:[.assets[].name]}'
gh release download v0.1.2-rc3 -p 'latest.json' -D /tmp/v012rc3-latest --clobber
jq . /tmp/v012rc3-latest/latest.json
gh release download v0.1.2-rc3 -p '*.sig' -D /tmp/v012rc3-assets --clobber
find /tmp/v012rc3-assets -name '*.sig' -maxdepth 1 -printf '%f\n' | sort
```

Observed CI jobs:

```text
build (ubuntu-22.04, x86_64-unknown-linux-gnu, ...)
build (macos-14, aarch64-apple-darwin, ...)
build (windows-2022, x86_64-pc-windows-msvc, ...)
release
```

All jobs concluded `success`.

Observed signed assets:

```text
Calibra-0.1.2-1.x86_64.rpm.sig
Calibra.app.tar.gz.sig
Calibra_0.1.2_amd64.AppImage.sig
Calibra_0.1.2_amd64.deb.sig
Calibra_0.1.2_x64-setup.exe.sig
Calibra_0.1.2_x64_en-US.msi.sig
```

Observed `latest.json` platform URLs:

```text
linux-x86_64: https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.2-rc3/Calibra_0.1.2_amd64.AppImage
windows-x86_64: https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.2-rc3/Calibra_0.1.2_x64-setup.exe
darwin-aarch64: https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.2-rc3/Calibra.app.tar.gz
```

`v0.1.2-rc1` failed CI because `serde_json` was missing from the Tauri crate dependencies. `v0.1.2-rc2` produced signed artifacts but generated a Linux updater URL for the RPM instead of the AppImage. Both issues were fixed before `v0.1.2-rc3`.

## Phase 4: Windows v0.1.1 To v0.1.2 Update Verification

Status: blocked.

Evidence commands:

```bash
command -v hcloud || true
hcloud context list 2>/dev/null || true
hcloud server list 2>/dev/null || true
for c in hcloud az aws gcloud multipass virsh qemu-system-x86_64 VBoxManage; do printf '%s ' "$c"; command -v "$c" || true; done
virsh list --all 2>&1 || true
git show v0.1.1:apps/desktop-tauri/src-tauri/Cargo.toml | rg -n 'updater|tauri-plugin' || true
git show v0.1.1:apps/desktop-tauri/src-tauri/src/main.rs | rg -n 'updater|check_update|update' || true
git show v0.1.1:apps/desktop-tauri/src-tauri/tauri.conf.json | rg -n 'updater|latest.json|pubkey|createUpdaterArtifacts' || true
gh release view v0.1.1 --json tagName,isDraft,isPrerelease,assets --jq '{tagName,isDraft,isPrerelease,assets:[.assets[].name]}'
gh release view --json tagName,url --jq '{latest:.tagName,url}'
```

Observed results:

```text
hcloud: not installed or not configured
virsh: installed
qemu-system-x86_64: installed
virsh list --all: no VMs
v0.1.1 Cargo.toml: only tauri-plugin-shell is present; no tauri-plugin-updater
v0.1.1 main.rs: no updater setup or update check
v0.1.1 tauri.conf.json: no updater endpoint, pubkey, or updater artifact config
v0.1.1 release assets: installers only; no .sig files and no latest.json
current latest release: v0.1.1
```

Conclusion: a clean Windows VM could not be provisioned from this machine, and the published `v0.1.1` binary appears unable to auto-update because it does not contain updater code or updater configuration. The `v0.1.2-rc3` release was left as a draft and was not promoted to `latest`.

Normal user impact if shipped now: v0.1.1 users would most likely need to manually install v0.1.2 once. After that manual install, v0.1.2+ users should be on the signed updater path for future releases.

## Phase 5: Public v0.1.2 Release

Status: not started.

Reason: Phase 4 did not produce positive end-to-end update evidence.

## Phase 6: Existing User Smoke Test

Status: not started.

Reason: Phase 5 was not started.
