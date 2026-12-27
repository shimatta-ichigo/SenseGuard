# SenseGuard

[![CI](https://github.com/shimatta-ichigo/SenseGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/shimatta-ichigo/SenseGuard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1E4D3E.svg)](LICENSE)

**SenseGuard** is an offline, non-invasive multi-modal behavioral screening research prototype for observing early Autism Spectrum Disorder (ASD) indicators on CPU-only edge hardware (Raspberry Pi 4 Model B, 8 GB). It fuses four contactless behavioral modalities (eye gaze tracking, repetitive upper-body movement, auditory reaction and vocal prosody, and dual-camera postural balance) into a calibrated `0-100` decision-level screening risk index with automated clinical reporting and 58 mm thermal receipt printing.

> **Clinical Disclaimer:** SenseGuard is an early behavioral screening research aid only. It does **not** diagnose Autism Spectrum Disorder (ASD) and does not replace standardized clinical assessment by qualified healthcare professionals.

## Project Context & Personal Contributions

Developed as a team Integrated Design Project (IDP) at the Faculty of Electronics and Computer Technology and Engineering (FTKEK), Universiti Teknikal Malaysia Melaka (UTeM). While physical enclosure and balance-beam fabrication were shared across the team, **Fath Shahril** led and implemented the end-to-end software, AI/ML, and edge integration stack:

- Multi-modal signal processing and portable JSON calibration pipeline across 9 public ASD/TD research datasets (cross-validated ROC-AUC, 95% bootstrap CIs, Youden operating points, and cross-sensor Kinect-to-RGB validation).
- Hands-free 2-stage 5-point 2D affine webcam gaze calibration, dual-camera BlazePose balance tracking, and contactless Silero VAD v5 + Librosa pYIN audio analysis.
- Offline Starlette + Uvicorn ASGI web console (`src/senseguard/web/`), binary WebSocket streaming, zero-scroll 16:9 Summary dashboard, per-station recording archive with ZIP export, and pure-Python Bluetooth RFCOMM ESC/POS thermal receipt printing.
- Automated verification suite (`64` unit and ASGI integration tests) and Raspberry Pi 4B `aarch64` deployment automation.

## System Architecture

![SenseGuard Edge Hardware and Offline Inference Architecture](docs/figures/fig_hardware_architecture.png)

## Offline Clinical Console (Face-Free Synthetic Demo)

| Step 1: Screening Consent & Clinical Reminder | Zero-Scroll 16:9 Summary Dashboard (`DEMO-01`) |
| :---: | :---: |
| ![SenseGuard Welcome Screen](docs/figures/fig_ui_welcome.png) | ![SenseGuard Zero-Scroll Summary Dashboard](docs/figures/fig_ui_summary_dashboard.png) |

## Quantitative Validation & Ablation Summary

Rather than training deep networks from scratch on small pediatric samples, SenseGuard pairs frozen pretrained edge backbones (`MediaPipe FaceLandmarker`, `BlazePose Lite`, `Silero VAD v5 ONNX`) with portable pure-NumPy calibrated logistic scorers (`models/*_calibrator.json`, `<= 1e-12` parity with `scikit-learn`) combined via renormalized decision-level fusion (`0.30 Gaze + 0.30 Movement + 0.25 Audio + 0.15 Balance`). Full mathematical definitions, dataset DOIs, and within-ASD longitudinal severity validations (ASDSpeech `r = 0.6297` at T2; DREAM `n = 61`) are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

| Station | Public Calibration Cohort | Raw / Baseline AUC | Deployed AUC (95% Bootstrap CI) | Youden Sens / Spec |
| :--- | :--- | :---: | :---: | :---: |
| **1A. Eye Gaze (30%)** | Figshare 20113592 (`n = 57`) | `0.8086` (1D) | **`0.8185`** (`0.693-0.925`) | `0.741` / `0.867` |
| **1A. External Gen.** | NIH Movie 15 Hz (`n = 99`) | N/A | **`0.6975`** (`0.580-0.809`) | `0.528` / `0.873` |
| **1B. Movement (30%)** | AV-ASD + SSBD+ + StimASD (`n = 86`) | `0.6908` (physics) | **`0.7402`** (`0.616-0.848`) | `0.529` / `0.944` |
| **2. Child Audio (25%)** | AVSRT-Autism (`n = 409`) | `0.5869` (1-chime) | **`0.6638`** (`0.610-0.717`) | `0.661` / `0.622` |
| **3. Balance Beam (15%)** | Dryad Gait RGB (`n = 98`) | `0.5156` (physics) | **`0.6704`** (`0.553-0.789`) | `0.660` / `0.813` |

On Station 3 (Dryad Gait), the deployed monocular RGB MediaPipe model (`AUC 0.6704`) recovers 91% of the 3D Kinect v2 upper bound (`AUC 0.7338`) and generalizes across sensors (`Kinect -> RGB 0.6346`, `RGB -> Kinect 0.6596`).

![Four-Station ROC Curves](docs/figures/fig_roc_curves_4stations.png)

![Station Calibration AUC and Bootstrap 95% CI](docs/figures/fig_calibration_auc_ci.png)

## Key Engineering Trade-Offs

- **Starlette Binary WebSockets over Streamlit:** Replaced an early Streamlit prototype with Starlette + Uvicorn (`/ws/video`, `/ws`), eliminating full-script UI reruns and sustaining low-latency camera tracking, 5-point calibration, and 60 fps spring-physics gauges on Raspberry Pi 4B.
- **Portable JSON Weights over Pickled Models:** Live calibrators store `StandardScaler + LogisticRegression` coefficients as plain JSON evaluated in NumPy, preventing cross-architecture `joblib`/`scikit-learn` deserialization failures between Windows x86_64 and Pi `aarch64`.
- **Bluetooth RFCOMM Printer Isolation:** All four Raspberry Pi 4B USB ports are occupied by three webcams and one contactless USB microphone under a shared 1.2 A USB rail limit. Driving the 5V 2A MPT-II 58 mm ESC/POS thermal printer over Bluetooth Classic SPP (`/dev/rfcomm0`) with dedicated power prevents brownouts and preserves all four USB sensing ports.
- **Patient Privacy by Design:** Screening sessions run 100% offline with zero cloud telemetry, ephemeral rotated form input names (`autocomplete="off"`) plus Chromium `--incognito` kiosk mode to prevent browser form-history leakage of prior children's names, and station-organized local recordings (`1A_Eye_Gaze/`, `1B_Movement/`, `2_Child_Audio/`, `3_Balance_Beam/`).

## Limitations & Clinical Scope

- Calibrators are trained on heterogeneous public proxy datasets rather than a unified prospective clinical cohort completing all four tasks together; live fusion weights and thresholds require prospective recalibration against ADOS-2.
- Auditory latency calibration maps spoken chime responses onto AVSRT button-press reaction distributions, and balance posture calibration maps narrow-beam walking onto Dryad flat-floor gait data.
- Current norms target ages `2-6` years under controlled indoor lighting and low ambient noise; IRB approval and guardian consent are mandatory before clinical trials. See [docs/METHODOLOGY.md](docs/METHODOLOGY.md#5-limitations-and-clinical-translation-requirements) for full caveats.

## Repository Layout

```text
.github/workflows/ci.yml              Automated Ubuntu CI (compileall, JS syntax, DOM parity, pytest)
CITATION.cff                          Academic citation metadata (GitHub "Cite this repository")
LICENSE                               MIT License
config/settings.yaml                  Hardware, signal processing, and fusion thresholds
docs/METHODOLOGY.md                   Architecture, fusion equations, ablation tables, DOIs & limitations
docs/figures/                         Hardware schematic, face-free UI captures, ROC-AUC & CI figures
models/*_calibrator.json              Portable pure-NumPy calibrated scoring weights
scripts/                              Model fetcher, Pi setup/deploy, Bluetooth printer service, training/eval
src/senseguard/capture/               Camera streaming, audio I/O, HDMI stimulus, station-folder recorder
src/senseguard/modules/               Gaze, stimming, audio/VAD, and balance feature extractors
src/senseguard/fusion/                Renormalized decision-level fusion and clinical taxonomy
src/senseguard/reporting/             PDF, Excel, risk gauge, and 58 mm ESC/POS thermal receipt engine
src/senseguard/web/                   Starlette ASGI server, live engine, and offline HTML/CSS/JS console
tests/                                64 unit and ASGI integration tests
```

## Quickstart & Reproducibility

### Local Desktop Setup & Verification

```powershell
git clone https://github.com/shimatta-ichigo/SenseGuard.git
cd SenseGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts\download_models.py
pytest -q
python -m senseguard.web --port 8000 --open
```

`scripts/download_models.py` downloads the three frozen Tier 1 model binaries (`face_landmarker.task`, `pose_landmarker_lite.task`, `silero_vad.onnx`), which are intentionally excluded from Git. Re-running dataset calibration and paper figure generation requires placing the public cohorts cited in [docs/METHODOLOGY.md](docs/METHODOLOGY.md) under `data/datasets/` and running `scripts/train_from_datasets.py`, `scripts/eval_public_datasets.py`, and `scripts/generate_paper_figures.py`.

### Raspberry Pi 4B (`aarch64`) Deployment

Use 64-bit Raspberry Pi OS (Bookworm or Trixie, `aarch64`) with a 5V/3A USB-C PSU and active cooling:

```powershell
# Deploy from Windows host (excludes .venv and raw datasets automatically)
powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target rasbpi@idp.local

# Fast code-only sync (~1.5 MB)
powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target rasbpi@idp.local -CodeOnly
```

```bash
# On Raspberry Pi 4B
cd ~/SenseGuard
bash scripts/setup_pi.sh
python scripts/bench_pi.py --live-camera 0

# Launch LAN console (http://<pi-ip>:8000) or fullscreen incognito HDMI kiosk
bash scripts/run_pi.sh
bash scripts/run_pi.sh --kiosk

# Optional: persist paired 58 mm Bluetooth ESC/POS thermal printer (/dev/rfcomm0) on boot
bash scripts/setup_thermal_printer_bt.sh <PRINTER_BT_MAC> 1
```

## Citation

If you reference SenseGuard in academic work, use GitHub's **Cite this repository** button (powered by [CITATION.cff](CITATION.cff)):

```bibtex
@software{shahril_senseguard_2026,
  author       = {Shahril, Fath},
  title        = {{SenseGuard: Offline Multi-Modal Behavioral Screening Prototype for Early ASD Indicators}},
  version      = {0.1.0},
  year         = {2026},
  url          = {https://github.com/shimatta-ichigo/SenseGuard}
}
```
