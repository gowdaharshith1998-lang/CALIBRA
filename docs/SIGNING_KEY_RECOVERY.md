# Signing Key Recovery

Calibra updater signatures are verified against the public key embedded in `apps/desktop-tauri/src-tauri/tauri.conf.json`.

## Key File Hashes

These hashes identify the current updater key files without exposing the private key or password:

```text
42d77b1e29866fda0fd9922db249291ea63aa4cbee6033515c6a9c5cfb10bdc6  /home/harsh/.calibra-updater-key
7b72c57a89e559412c4cd176e72b231ef2e057ccd8a1cfdf46b92178e8f286cf  /home/harsh/.calibra-updater-key.password
9c3458e5b781dd37c3100a30870e8011a527221852dd599611398dc9b084a18f  /home/harsh/.calibra-updater-key.pub
```

## Public Key

```text
dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDM4REU3M0NEOTdBRjVFMzMKUldRelhxK1h6WFBlT05sMVNxR0ptR1NTUWh2UXAzSURqL29ETElKUHk1NzFBQWViSHcwTHRad0oK
```

## No Recovery Path

If `~/.calibra-updater-key` is lost, you cannot publish auto-updates that current users will accept. You will need to publish a manual-download release that switches users to a new keypair. There is no recovery path.

## New Machine Recovery Sequence

1. Copy `~/.calibra-updater-key`, `~/.calibra-updater-key.password`, and `~/.calibra-updater-key.pub` from backup onto the new machine.
2. Verify the copied files match the SHA256 hashes above.
3. Set GitHub Actions secrets from the restored private key and password files:

```bash
gh secret set TAURI_SIGNING_PRIVATE_KEY < ~/.calibra-updater-key
gh secret set TAURI_SIGNING_PRIVATE_KEY_PASSWORD < ~/.calibra-updater-key.password
```

4. Confirm the secrets exist:

```bash
gh secret list | rg TAURI_SIGNING
```

5. Continue the normal release process.
