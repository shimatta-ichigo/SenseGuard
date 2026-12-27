# SenseGuard

Offline, non-invasive multi-modal behavioral screening prototype for observing early Autism Spectrum Disorder (ASD) indicators on desktop and Raspberry Pi 4 Model B (8 GB).

> **Clinical Disclaimer:** SenseGuard is a behavioral screening aid only. It does **not** diagnose Autism Spectrum Disorder (ASD) and does not replace formal evaluation by qualified healthcare professionals.

## System Overview

SenseGuard runs four sequential behavioral screening stations and combines completed stations into a canonical `0-100` decision-level weighted risk index (`0-33 Low Risk`, `34-66 Medium Risk`, `67-100 High Risk`), renormalized over completed stations:

| Station | Weight | Live Signal Pipeline | Calibration Dataset | Cross-Validated ROC-AUC |
| :--- | :---: | :--- | :--- | :---: |
| **1A. Eye Gaze** | 30% | MediaPipe FaceLandmarker + 2-stage 5-point 2D affine calibration | Figshare Eye-Tracking ASD (`n = 57`) | `0.8086` (1D) / `0.8185` (full) |
| **1B. Movement** | 30% | MediaPipe BlazePose Lite + 1.5-6.0 Hz FFT oscillation analysis | AV-ASD + SSBD+ + StimASD (`n = 86`) | `0.7402` (OOF CV) |
| **2. Child Audio** | 25% | Contactless USB mic + Silero VAD v5 (ONNX) + Librosa pYIN `F0 IQR` | AVSRT-Autism (`n = 409`) | `0.6638` (3D) / `0.5869` (1D) |
| **3. Balance Beam** | 15% | Dual-camera (front + side) BlazePose Lite hip sway, tilt & step-offs | Dryad Gait ASD vs TD (`n = 98`) | `0.6704` (5-fold RGB) |

## Architecture Highlights

1. **Offline Local Web Console (`src/senseguard/web/`):** Starlette + Uvicorn ASGI backend with binary WebSocket video (`/ws/video`), live telemetry WebSocket (`/ws`), 100% self-hosted offline fonts, 60 fps spring-physics risk speedometer, live zoom/pan signal graphs, and a zero-scroll 16:9 Summary Report dashboard with native `<dialog>` detail overlays.
2. **2-Stage 5-Point Eye Gaze Calibration:** Hands-free face framing guide followed by a 5-point X-layout 2D affine gaze calibration with per-axis error gating and Spacebar/click toddler override.
3. **Strictly Contactless Audio & Dual-Camera Balance:** Tabletop USB condenser microphone (no clip-on mic) with software-logged 3-chime reaction latency, plus synchronized front/side webcam tracking on the balance beam.
4. **Structured Offline Exports & Recording Folders:** Saves JSON, 2-page clinical PDF, and cumulative multi-session Excel (`.xlsx`) reports, and automatically organizes MP4/WAV captures into per-station folders (`1A_Eye_Gaze/`, `1B_Movement/`, `2_Child_Audio/`, `3_Balance_Beam/`) under `~/Documents/SenseGuard_Recordings/` with one-click station `.zip` downloads.
5. **58 mm Thermal Summary Printing (`ESC/POS`):** Pure-Python ESC/POS receipt formatter (`32` columns) supporting Bluetooth RFCOMM (`/dev/rfcomm0`) and USB (`/dev/usb/lp0`) for portable 58 mm printers such as the MPT-II, with automatic single-shot printing on entering Summary plus manual reprint and hardware test controls.

## Validation Figures

![Four-Station ROC Curves](docs/figures/fig_roc_curves_4stations.png)

![Station Calibration AUC and Bootstrap 95% CI](docs/figures/fig_calibration_auc_ci.png)

## Repository Layout

```text
config/settings.yaml                  Hardware, signal processing, and fusion thresholds
models/*_calibrator.json              Portable trained scoring calibrators
scripts/                              Model downloader, Pi setup, SSH deploy, and training/eval tools
src/senseguard/capture/               Camera streaming, audio I/O, HDMI stimulus, station-folder recorder
src/senseguard/modules/               Gaze, stimming, audio/VAD, and balance feature extractors
src/senseguard/fusion/                Weighted multi-modal risk fusion and clinical taxonomy
src/senseguard/reporting/             PDF, Excel, risk gauge, and 58 mm ESC/POS thermal printer
src/senseguard/web/                   Starlette server, real-time engine, and offline HTML/CSS/JS console
tests/                                Unit and ASGI integration test suite
```

## Setup & Launch (Windows / Desktop Development)

```powershell
cd C:\SenseGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts\download_models.py
pytest
python -m senseguard.web --port 8000 --open
```

`scripts/download_models.py` fetches the three pretrained edge binaries (`face_landmarker.task`, `pose_landmarker_lite.task`, and `silero_vad.onnx`), which are intentionally excluded from Git.

## Deploy to Raspberry Pi 4B (8 GB) over SSH

### 1. Raspberry Pi OS Requirements

Use **Raspberry Pi OS (64-bit) with Desktop** (Debian 12 Bookworm or Debian 13 Trixie, `aarch64`) with SSH enabled. Do not use 32-bit OS (`armhf`), as official `mediapipe` and `onnxruntime` wheels require `aarch64`. Power the Pi 4B with a 5V/3A USB-C PSU and active cooling.

### 2. Sync Code from Windows

Do not run `scp -r C:\SenseGuard` (excludes `.venv` and offline datasets automatically when using the filtered deployer):

```powershell
cd C:\SenseGuard
# First deploy (code + config + tests + models + compact replay clips)
powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target rasbpi@idp.local

# Fast code-only sync (~1.5 MB)
powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target rasbpi@idp.local -CodeOnly

# Preview payload without transferring
powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -DryRun
```

### 3. Setup, Launch & Optional Thermal Printer on Raspberry Pi

```bash
ssh rasbpi@idp.local
cd ~/SenseGuard
bash scripts/setup_pi.sh
python scripts/bench_pi.py --live-camera 0

# Launch LAN web console (open http://<pi-ip>:8000 from laptop or tablet)
bash scripts/run_pi.sh

# Launch fullscreen HDMI kiosk (incognito) + LAN console together
bash scripts/run_pi.sh --kiosk

# Optional: auto-boot fullscreen kiosk on startup (pass --remove to undo)
bash scripts/install_pi_autostart.sh

# Optional: bind paired 58 mm Bluetooth ESC/POS thermal printer to /dev/rfcomm0 on boot
bash scripts/setup_thermal_printer_bt.sh <PRINTER_BT_MAC> 1
```
