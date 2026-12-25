# SenseGuard

Non-invasive, contactless multi-modal behavioral screening prototype for early ASD indicator observation on desktop and Raspberry Pi 4B (8GB).

> **Disclaimer:** SenseGuard is a behavioral screening aid only. It does **not** diagnose Autism Spectrum Disorder (ASD) and does not replace clinical assessment by qualified healthcare professionals.

## Key Engineering Highlights
1. **Strictly Contactless Audio:** Uses a tabletop USB condenser microphone (no clip-on lavalier mic; Pi 4B has no analog mic-in) with Silero VAD v5 (ONNX) and Librosa pYIN pitch tracking.
2. **Low-Latency Local Web Architecture:** Native Starlette + Uvicorn + binary WebSocket video (`/ws/video`) and telemetry (`/ws/telemetry`) with a 60 fps spring-physics risk speedometer, selfie-mirrored camera-synced positioning guide, hands-free 3-angle head calibration, Excel/PDF/JSON reporting, and Station 1B/3 pose visibility checks.
3. **Age-Appropriate Tasks:** Software-logged 3-chime auditory cue reaction latency (`t0`), head-degree verified eye-gaze tracking, FFT repetitive-motion detection, and postural balance analysis.
4. **Canonical 0-100 Risk Scoring:** Unifies all four stations (`0-33 Low Risk`, `34-66 Medium Risk`, `67-100 High Risk`) with renormalized weighted fusion over completed stations (`gaze=0.30, stimming=0.30, audio=0.25, balance=0.15`).

## Setup & Launch (Windows Development / Demo)
```powershell
cd C:\SenseGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts\download_models.py
pytest
python -m senseguard.web --port 8000 --open
```

## Deploy from Windows to Raspberry Pi 4B (8GB) over SSH

### 1. Supported OS on the Pi microSD Card
Use **Raspberry Pi OS (64-bit) with Desktop** - either **Debian 13 "Trixie" (`aarch64`, Python 3.13)** or **Debian 12 "Bookworm" (`aarch64`, Python 3.11)** - and enable **SSH** + Wi-Fi/Ethernet under Raspberry Pi Imager OS Customization.
- Do **not** use 32-bit OS (`armhf`), as official `mediapipe` and `onnxruntime` wheels require `aarch64`.
- Power the Pi 4B with an official **5V/3A USB-C PSU** and active **heatsink + fan** cooling.

### 2. Transfer Code & Offline Demo Assets from Windows Command Prompt / PowerShell
Do **not** `scp -r C:\SenseGuard` (that copies 1.15 GB of Windows `.venv` and 8.9 GB of offline training archives). Use the filtered SSH deployer instead:

```cmd
cd C:\SenseGuard
powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target pi@raspberrypi.local
```

- First deploy pushes `~93 MB` (code, config, tests, pre-downloaded `.task`/`.onnx` models, portable calibrators, Examiner Proof figures/metrics, and compact `AV-ASD / SSBD+ / StimASD` replay clips).
- Follow-up code edits sync in `~1 s` (`~1.5 MB`):
  ```cmd
  powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target pi@raspberrypi.local -CodeOnly
  ```
- Preview payload without transferring:
  ```cmd
  powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -DryRun
  ```

### 3. One-Time Setup & Launch on the Raspberry Pi 4B
```bash
ssh pi@raspberrypi.local
cd ~/SenseGuard
bash scripts/setup_pi.sh
python scripts/bench_pi.py --live-camera 0

# Launch LAN server (open http://<pi-ip>:8000 from laptop/tablet)
bash scripts/run_pi.sh

# Or launch fullscreen Station 1 HDMI kiosk + LAN server together
bash scripts/run_pi.sh --kiosk

# Optional: auto-boot fullscreen kiosk when Pi powers on (use --remove to undo)
bash scripts/install_pi_autostart.sh
```
