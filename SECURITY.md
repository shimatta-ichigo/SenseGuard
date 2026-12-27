# Security Policy

## Supported Versions

Security and privacy fixes are maintained on the `main` branch (`0.1.x`):

| Version | Supported |
| :--- | :---: |
| `0.1.x` (`main`) | Yes |

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities or participant-privacy bugs.

1. Use GitHub's **Security** tab -> **Advisories** -> **Report a vulnerability** (Private Vulnerability Reporting) on https://github.com/shimatta-ichigo/SenseGuard.
2. Include a concise description of the issue, affected file paths or routes, reproduction steps, and potential impact.

Maintainer `@shimatta-ichigo` will acknowledge valid reports and coordinate a fix before public disclosure.

## Deployment Security & Privacy Boundaries

SenseGuard is designed for **offline, local-network (LAN) or single-device kiosk operation** on a Raspberry Pi 4 Model B or local desktop:

- **Not Internet-Facing:** `scripts/run_pi.sh` binds Uvicorn to `0.0.0.0:8000` for local LAN operator access (laptop/tablet on the same isolated network) without authentication or TLS. Do not expose port `8000` to the public internet or untrusted networks.
- **Local Participant Data Only:** Screening reports (`data/sessions/`) and recorded station media (`~/Documents/SenseGuard_Recordings/`) remain strictly on local storage and are excluded from Git via `.gitignore`.
- **Browser Form Privacy:** Child intake inputs disable browser autofill (`autocomplete="off"` with per-session rotated input names), and `--kiosk` launches Chromium with `--incognito` to avoid persisting participant names on shared devices.
- **File Download Isolation:** Media download (`/api/videos/{folder}/{filename}`, `/api/videos/zip/{station}`) and session loading (`/api/sessions/load`) enforce allowlisted folders, media extensions, and resolved-path containment checks against directory traversal.
- **Clinical Scope:** SenseGuard is a non-invasive behavioral screening prototype only and is not a certified medical device. Institutional Review Board (IRB) approval and guardian consent are required before human-subjects clinical use.
