# Auto Update

Calibra v0.1.2 uses the Tauri 2 updater plugin with signed artifacts served from GitHub Releases.

## Flow

1. The desktop shell starts its sidecars and waits for the local API health check.
2. The Tauri updater checks `https://github.com/gowdaharshith1998-lang/CALIBRA/releases/latest/download/latest.json`.
3. Tauri verifies the selected platform artifact with the public minisign key embedded in `apps/desktop-tauri/src-tauri/tauri.conf.json`.
4. If a newer version exists, the Rust startup task shows a native Tauri dialog.
5. If the user clicks Install, Tauri downloads, verifies, installs, and restarts the app.

No telemetry is sent. The only network request added by this feature is the startup poll for `latest.json`.

## Keys

The local updater keypair was generated with:

```bash
npx @tauri-apps/cli signer generate -w ~/.calibra-updater-key
```

The public key lives in `apps/desktop-tauri/src-tauri/tauri.conf.json` under `plugins.updater.pubkey`.

The private key must be stored in GitHub Actions secrets:

- `TAURI_SIGNING_PRIVATE_KEY`
- `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`

Do not commit the private key or password. Losing the private key means existing users cannot receive future signed updates from this key.

## Release Manifest

CI builds updater artifacts with `bundle.createUpdaterArtifacts = true`, collects each `.sig` file, and runs:

```bash
python scripts/generate_updater_manifest.py --assets-dir release-assets --version "$CALIBRA_VERSION" --tag "$GITHUB_REF_NAME"
```

The script writes `release-assets/latest.json` for the release upload.

## Platform Notes

- macOS: builds remain unsigned and unnotarized in v0.1.2. Gatekeeper warnings still apply until notarization is added later.
- Windows: builds remain unsigned. SmartScreen/UAC prompts may still appear.
- Linux: AppImage updates depend on the downloaded AppImage artifact and its `.sig` file being present in the GitHub release.
