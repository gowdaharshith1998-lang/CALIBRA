# Security Policy

## Supported Versions

Calibra is pre-1.0 software. Security fixes are applied to the latest released
minor version only.

| Version | Supported          |
| ------- | ------------------ |
| 0.3.x   | :white_check_mark: |
| < 0.3   | :x:                |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Report privately through GitHub's
[Security Advisories](https://github.com/gowdaharshith1998-lang/CALIBRA/security/advisories/new)
("Report a vulnerability"). If you cannot use that channel, email
`gowdaharshith1998@gmail.com` with the details.

Please include:

- A description of the issue and the impact you believe it has.
- Steps to reproduce, or a proof-of-concept.
- The affected version, platform, and configuration.

You can expect:

- An acknowledgement within **3 business days**.
- A triage assessment and severity rating within **10 business days**.
- Coordinated disclosure once a fix is available. We will credit reporters who
  wish to be named.

## Scope

Calibra runs locally and binds to `localhost` only — there is no telemetry,
authentication, or cloud sync. The most relevant areas for security review are:

- The local FastAPI surface (`brain/local_api`).
- The desktop runtime and auto-update path (`apps/`, `docs/AUTO_UPDATE.md`).
- The built-in scrape tool and any code that fetches remote content.
- Model and manifest loading from third-party sources.

Out of scope: vulnerabilities that require an already-compromised local machine
or physical access to the host.
