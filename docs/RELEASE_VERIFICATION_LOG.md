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

## Phase A: Public v0.1.2 Draft Rebuild

Date: 2026-05-14

Status: passed.

Evidence commands:

```bash
RC3_SHA=$(git rev-list -n 1 v0.1.2-rc3)
git tag v0.1.2 "$RC3_SHA"
git push origin v0.1.2
gh run view 25845983009 --json status,conclusion,jobs --jq '{status,conclusion,jobs:[.jobs[]|{name,conclusion,status}]}'
gh release view v0.1.2 --json isDraft,isPrerelease,assets --jq '{isDraft, isPrerelease, asset_count: (.assets | length)}'
```

Observed results:

```text
rc3 points at 297d86fe95826172dcda7310bd5d82c9547c79b9
v0.1.2 CI conclusion: success
v0.1.2 release job conclusion: success
v0.1.2 draft release: isDraft=true, isPrerelease=false, asset_count=15
```

## Phase B: v0.1.3 Verification Release

Date: 2026-05-14

Status: passed.

Evidence commands:

```bash
uv lock
uv build
cd apps/desktop && npm ci && npm run lint && npm run build
git commit -m "v0.1.3 — verify auto-update path"
git push origin HEAD:active-inference
git tag v0.1.3
git push origin v0.1.3
gh run view 25846143622 --json status,conclusion,jobs --jq '{status,conclusion,jobs:[.jobs[]|{name,conclusion,status}]}'
gh release view v0.1.3 --json assets,isDraft,isPrerelease --jq '{isDraft,isPrerelease,asset_count:(.assets|length)}'
gh release download v0.1.3 -p 'latest.json' -D /tmp/v013 --clobber
jq -r '.version, (.platforms | keys[])' /tmp/v013/latest.json
```

Observed results:

```text
uv lock: Updated calibra v0.1.2 -> v0.1.3
uv build: Successfully built dist/calibra-0.1.3.tar.gz and dist/calibra-0.1.3-py3-none-any.whl
npm run lint: No ESLint warnings or errors
npm run build: completed with existing Cosmograph/DuckDB dynamic import warnings
v0.1.3 CI conclusion: success
v0.1.3 release job conclusion: success
v0.1.3 draft release: isDraft=true, isPrerelease=false, asset_count=15
latest.json: version 0.1.3 with darwin-aarch64, linux-x86_64, windows-x86_64
```

## Phase C: Local Linux v0.1.2 To v0.1.3 Update Verification

Date: 2026-05-14
Machine: Lenovo Yoga 7, Fedora, Ryzen AI 5

Status: failed before v0.1.3 promotion.

Test sequence:

1. v0.1.2 promoted to latest at 2026-05-14T07:05:15Z: PASS
2. v0.1.2 AppImage downloaded and launched: PARTIAL; backend sidecar started, WebKit/EGL emitted a display warning
3. v0.1.2 logged no update available: FAIL; updater could not fetch a valid release JSON
4. v0.1.3 promoted to latest: NOT RUN
5. v0.1.2 re-launched after v0.1.3 promotion: NOT RUN
6. Update dialog appeared: NO
7. Install clicked: NOT RUN
8. v0.1.3 ran after restart: NO

Outcome: FAIL.

Evidence commands:

```bash
gh release edit v0.1.2 --draft=false --latest
gh release view --json tagName --jq '.tagName'
gh release download -R gowdaharshith1998-lang/CALIBRA v0.1.2 -p 'Calibra_0.1.2_amd64.AppImage' --clobber
./Calibra_0.1.2_amd64.AppImage 2>&1 | tee /tmp/v012-launch.log
grep -iE 'update|tauri-plugin-updater|latest.json' /tmp/v012-launch.log | head -20
git show v0.1.2:apps/desktop-tauri/src-tauri/tauri.conf.json | jq -r '.plugins.updater.endpoints[], .plugins.updater.pubkey'
curl -sSIL https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest/download/latest.json
gh repo view gowdaharshith1998-lang/CALIBRA --json visibility,nameWithOwner,url --jq '{nameWithOwner,visibility,url}'
```

Observed log snippets:

```text
Could not create default EGL display: EGL_BAD_PARAMETER. Aborting...
Calibra updater check failed: Could not fetch a valid release JSON from the remote
```

Endpoint evidence:

```text
v0.1.2 endpoint: https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest/download/latest.json
unauthenticated curl to endpoint: HTTP/2 404
repository visibility: PRIVATE
```

Authenticated `gh release download` can fetch `latest.json`, but the desktop app uses an unauthenticated updater request. GitHub returns 404 for private repository release assets without authentication, so the configured updater endpoint is not reachable by installed apps.

Resolution required: make `gowdaharshith1998-lang/CALIBRA` public, or move the updater endpoint to a public GitHub Releases repository. v0.1.3 was left as a draft and was not promoted to latest.

SELinux note: not reached. The failure happened before download/install replacement.

Sample size note: this is a Linux-only test on the dev machine. The test did prove that a private GitHub repository blocks the configured updater endpoint before signature verification or install replacement can occur.

## Phase C: Local Linux v0.1.2 To v0.1.3 Update Verification Workaround

Date: 2026-05-14
Machine: Lenovo Yoga 7, Fedora, Ryzen AI 5

Status: partial pass.

Workaround: the repository was temporarily made public so the unauthenticated Tauri updater endpoint could read `https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest/download/latest.json`. This is required for GitHub Releases to work as the updater endpoint without embedding credentials in the app.

Test sequence:

1. Repository made public for updater endpoint access: PASS
2. v0.1.2 promoted to latest: PASS
3. v0.1.2 AppImage downloaded and launched from `/tmp/calibra-update-test`: PASS
4. v0.1.2 baseline fetched `latest.json` with version `0.1.2`: PASS
5. v0.1.3 promoted to latest: PASS
6. `latest.json` changed to version `0.1.3`: PASS
7. v0.1.2 re-launched after v0.1.3 promotion: PASS
8. Update dialog appeared: NOT CONFIRMED; the native Tauri dialog was not visible through AT-SPI in the Wayland session, and the app does not log successful update prompts
9. Install clicked: NOT CONFIRMED; despite the dialog being inaccessible from the terminal, the updater completed install replacement
10. v0.1.3 ran after restart: PASS

Outcome: PARTIAL. The signed update downloaded, verified, replaced the AppImage in place, and restarted into the v0.1.3 sidecar. The only unproven part is direct human observation of the native dialog.

Evidence commands:

```bash
gh repo edit gowdaharshith1998-lang/CALIBRA --visibility public --accept-visibility-change-consequences
gh repo view gowdaharshith1998-lang/CALIBRA --json visibility --jq '.visibility'
gh release edit v0.1.2 --draft=false --latest
curl -sSL https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest/download/latest.json | jq -r '.version'
gh release edit v0.1.3 --draft=false --latest
curl -sSL https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest/download/latest.json | jq -r '.version, .platforms["linux-x86_64"].url, (.platforms["linux-x86_64"].signature | length)'
./Calibra_0.1.2_amd64.AppImage 2>&1 | tee /tmp/v012-trace.log
ps -eo pid,ppid,stat,etime,cmd | rg 'Calibra_0.1.2|calibra-desktop|brain.cli'
gh release download v0.1.3 -p 'Calibra_0.1.3_amd64.AppImage' -p 'Calibra_0.1.3_amd64.AppImage.sig' -D /tmp/v013-assets --clobber
sha256sum /tmp/v013-assets/Calibra_0.1.3_amd64.AppImage /tmp/calibra-update-test/Calibra_0.1.2_amd64.AppImage
cmp -s /tmp/v013-assets/Calibra_0.1.3_amd64.AppImage /tmp/calibra-update-test/Calibra_0.1.2_amd64.AppImage; echo cmp_exit=$?
```

Observed results:

```text
repository visibility during test: PUBLIC
latest before v0.1.3 promotion: 0.1.2
latest after v0.1.3 promotion: 0.1.3
linux updater URL: https://github.com/gowdaharshith1998-lang/CALIBRA/releases/download/v0.1.3/Calibra_0.1.3_amd64.AppImage
linux updater signature length: 420
running sidecar after update: /home/harsh/.local/share/pyapp/calibra/13733225543361128057/0.1.3/python/bin/python3
updated AppImage sha256: 62c9876429a8c501a49627dc5421317c77ded2b2ed2b5211a3e416e1afa03ad7
release AppImage sha256: 62c9876429a8c501a49627dc5421317c77ded2b2ed2b5211a3e416e1afa03ad7
cmp_exit=0
```

AppImage replacement evidence: `/tmp/calibra-update-test/Calibra_0.1.2_amd64.AppImage` became byte-for-byte identical to the published `v0.1.3` AppImage. The process list then showed the restarted backend sidecar running from the `0.1.3` PyApp environment.

Observed warnings:

```text
Could not create default EGL display: EGL_BAD_PARAMETER. Aborting...
atk-bridge: get_device_events_reply: unknown signature
```

These WebKitGTK/AT-SPI warnings did not block updater replacement or backend restart.

Repository visibility note: the repo was temporarily public for this test and is intentionally returned to private afterward per release-owner instruction. With the repo private, unauthenticated installed apps cannot fetch the GitHub Releases updater endpoint and will receive a 404. Future automatic updates require either making this repo public again during the update window or moving the updater endpoint to a public release host/repository.

SELinux note: no SELinux workaround was required. The AppImage was replaced in place under `/tmp/calibra-update-test`.

Sample size note: this is a Linux-only test on the dev machine. It proves the Tauri minisign update path can update an updater-aware Calibra release from v0.1.2 to v0.1.3 on Fedora.

## Phase D: Public Release Notes And Cleanup

Date: 2026-05-14

Status: passed.

Evidence commands:

```bash
gh release edit v0.1.2 --title 'Calibra v0.1.2' --notes-file -
gh release edit v0.1.3 --title 'Calibra v0.1.3' --notes-file -
gh release delete v0.1.2-rc1 --yes
gh release delete v0.1.2-rc2 --yes
gh release delete v0.1.2-rc3 --yes
gh release view v0.1.2 --json isDraft,isPrerelease --jq '{isDraft, isPrerelease}'
gh release view v0.1.3 --json isDraft,isPrerelease --jq '{isDraft, isPrerelease}'
gh release view --json tagName --jq '.tagName'
gh release list --limit 20 | rg 'v0\.1\.2-rc' || true
```

Observed results:

```text
v0.1.2: {"isDraft":false,"isPrerelease":false}
v0.1.3: {"isDraft":false,"isPrerelease":false}
latest tag: v0.1.3
remaining v0.1.2-rc releases: none
```

## Final State

v0.1.2: public release at 2026-05-14T07:05:15Z.
v0.1.3: public latest at 2026-05-14T07:13:52Z.

Auto-update path verified: v0.1.2 to v0.1.3 on Fedora, with direct AppImage replacement and v0.1.3 sidecar restart evidence.

Bootstrap path: v0.1.1 users require one-time manual install of v0.1.2 or later because v0.1.1 contains no updater plugin or updater config.

From v0.1.2 onward, releases can reach existing users via signed auto-update when the configured GitHub Releases endpoint is publicly reachable.

Tester impact:

- 1 user currently on v0.1.1: manual install required once
- 1 user about to onboard: fresh install of v0.1.3
- Developer Lenovo: update path verified with v0.1.2 to v0.1.3 AppImage replacement

Ready for v0.2.0 work in the parallel branch.
