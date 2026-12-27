# SenseGuard

[![CI](https://github.com/shimatta-ichigo/SenseGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/shimatta-ichigo/SenseGuard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1E4D3E.svg)](LICENSE)

SenseGuard is an offline, non-invasive multi-modal behavioral screening prototype built for CPU-only edge hardware (Raspberry Pi 4 Model B, 8 GB, `aarch64`). It combines four contactless behavioral assessments (eye gaze tracking, repetitive upper-body movement, auditory reaction and vocal prosody, and dual-camera postural balance) into a calibrated `0-100` screening risk index with local PDF, Excel, JSON, station-folder recording archive, and 58 mm Bluetooth ESC/POS thermal receipt output.

> **Clinical Scope:** SenseGuard is an early behavioral screening research aid only. It does **not** diagnose Autism Spectrum Disorder (ASD) and does not replace standardized clinical evaluation by qualified healthcare professionals.

## Project Context & Contributions

Built as a team Integrated Design Project (IDP) at the Faculty of Electronics and Computer Technology and Engineering (FTKEK), Universiti Teknikal Malaysia Melaka (UTeM). Physical enclosure and pine balance-beam fabrication were shared across the team; personal engineering scope covered the software, signal processing, dataset calibration, and Raspberry Pi hardware integration:

- Multi-modal feature extraction and portable JSON calibration across 10 public ASD/TD research cohorts (cross-validated ROC-AUC, 95% stratified bootstrap CIs, Youden thresholds, and cross-sensor Kinect-to-RGB evaluation).
- Hands-free two-stage 5-point 2D affine webcam gaze calibration, dual-camera BlazePose balance tracking, and contactless Silero VAD v5 plus Librosa pYIN audio analysis.
- Offline Starlette and Uvicorn ASGI console (`src/senseguard/web/`), binary WebSocket video streaming, zero-scroll 16:9 Summary dashboard, per-station recording ZIP exports, and pure-Python Bluetooth RFCOMM ESC/POS printing.
- Automated test suite (`64` unit and ASGI integration tests) and Raspberry Pi 4B `aarch64` provisioning and deployment scripts.

## System Architecture

```mermaid
flowchart LR
  subgraph IN["Sensor Inputs (4x Pi USB Ports, 1.2 A Shared Rail)"]
    C0["USB Cam 0 (Front Desk)\n1A Gaze + 1B Motion\n720p MJPG"]
    MIC["USB Condenser Mic\n2 Audio Response\n16 kHz / 48 kHz PCM"]
    C2["USB Cam 2 (Beam Front)\n3 Balance View 1\n640x480 @ 15 fps"]
    C4["USB Cam 4 (Beam Side)\n3 Balance View 2\n640x480 @ 15 fps"]
  end

  subgraph PI["Raspberry Pi 4 Model B (8 GB, aarch64, Offline)"]
    T1["Pretrained Edge Backbones\nFaceLandmarker (478 lm)\nBlazePose Lite (33 lm)\nSilero VAD v5 (ONNX)"]
    T2["Signal Extraction & JSON Calibrators\n5-pt 2D Affine Gaze | 1.5-6.0 Hz FFT\npYIN F0 | 4x NumPy Logistic Scorers"]
    FUS["Renormalized Late Fusion\n0.30 Gaze + 0.30 Move\n+ 0.25 Audio + 0.15 Balance"]
    SRV["Starlette + Uvicorn ASGI\nBinary /ws/video | Telemetry /ws\nPDF, Excel, ZIP, ESC/POS"]
    T1 --> T2 --> FUS --> SRV
  end

  subgraph OUT["Outputs & Peripherals"]
    UI["Operator Web Console\nZero-Scroll 16:9 Summary\nOffline Fonts & Zoom Plots"]
    HDMI["HDMI Child Display\n720p Stimulus + Audio Chimes"]
    PRT["MPT-II 58 mm Thermal Printer\n32-Col ESC/POS Slip\nDedicated 5V / 2A Power"]
  end

  C0 -->|V4L2 USB| T1
  MIC -->|ALSA / PortAudio| T1
  C2 -->|V4L2 USB| T1
  C4 -->|V4L2 USB| T1

  SRV <-->|"Wi-Fi LAN (HTTP + WS)"| UI
  SRV -->|"Micro-HDMI"| HDMI
  SRV -.->|"Bluetooth SPP (/dev/rfcomm0)"| PRT
```

## Offline Console (Synthetic `DEMO-01` Session)

| Step 1: Screening Consent & Clinical Reminder | Zero-Scroll 16:9 Summary Dashboard (`DEMO-01`) |
| :---: | :---: |
| ![SenseGuard Welcome Screen](docs/figures/fig_ui_welcome.png) | ![SenseGuard Zero-Scroll Summary Dashboard](docs/figures/fig_ui_summary_dashboard.png) |

## Quantitative Validation & Ablation Summary

Rather than training end-to-end deep networks on small pediatric samples, SenseGuard pairs frozen pretrained edge backbones (`MediaPipe FaceLandmarker`, `BlazePose Lite`, `Silero VAD v5 ONNX`) with portable pure-NumPy logistic calibrators (`models/*_calibrator.json`, `<= 1e-12` numerical parity with `scikit-learn`) combined via renormalized decision-level fusion (`0.30 Gaze + 0.30 Movement + 0.25 Audio + 0.15 Balance`). Full equations, all 12 ablation tracks, within-ASD severity validations (ASDSpeech `r = 0.6297` at T2; DREAM `n = 61`), and dataset DOIs are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

| Station | Public Calibration Cohort | Reference / Baseline AUC | Deployed AUC (95% Bootstrap CI) | Youden Sens / Spec |
| :--- | :--- | :---: | :---: | :---: |
| 1A. Eye Gaze (30%) | Figshare 20113592 (`n = 57`) | `0.8185` (3-feature ref) | **`0.8086`** (`0.684-0.914`) | `0.741` / `0.800` |
| 1A. External Eval | NIH Movie 15 Hz (`n = 99`) | N/A | **`0.6975`** (`0.580-0.809`) | `0.528` / `0.873` |
| 1B. Movement (30%) | AV-ASD + SSBD+ + StimASD (`n = 86`) | `0.6908` (raw physics) | **`0.7402`** (`0.616-0.848`) | `0.529` / `0.944` |
| 2. Child Audio (25%) | AVSRT-Autism (`n = 409`) | `0.5869` (1-chime 1D) | **`0.6638`** (`0.610-0.717`) | `0.661` / `0.622` |
| 3. Balance Beam (15%) | Dryad Gait RGB (`n = 98`) | `0.5156` (raw physics) | **`0.6704`** (`0.553-0.789`) | `0.660` / `0.813` |

Station 1A intentionally deploys the 1D fixation-ratio model (`model_1d`, `AUC 0.8086` in `models/gaze_calibrator.json`) rather than the 3-feature reference (`AUC 0.8185`) because webcam gaze capture at 15-30 Hz lacks the high-rate saccade and fixation-duration precision of laboratory eye trackers. On Station 3 (Dryad Gait), the deployed monocular RGB MediaPipe model (`AUC 0.6704`) recovers 91% of the 3D Kinect v2 upper bound (`AUC 0.7338`) and transfers across sensors (`Kinect -> RGB 0.6346`, `RGB -> Kinect 0.6596`).

![Four-Station ROC Curves](docs/figures/fig_roc_curves_4stations.png)

![Station Calibration AUC and Bootstrap 95% CI](docs/figures/fig_calibration_auc_ci.png)

## Open Public Datasets Used (10 Cohorts)

Raw multi-GB third-party cohorts (`~8.93 GB`) are excluded from Git under third-party dataset redistribution licenses and GitHub's `100 MB` file limit. Trained calibrators (`models/*_calibrator.json`), aggregate evaluation tables ([data/datasets/paper_metrics_table.csv](data/datasets/paper_metrics_table.csv), [data/datasets/calibration_report.json](data/datasets/calibration_report.json)), and the download/training pipeline (`scripts/train_from_datasets.py`) are committed so every number can be reproduced directly from the original authors:

| # | Public Dataset | Station / Role | Evaluated Cohort | Original Source / DOI |
| :-: | :--- | :--- | :---: | :--- |
| 1 | Eye-Tracking ASD (Figshare 20113592) | 1A Eye Gaze calibration | `n = 57` (`27` ASD / `30` TD) | [DOI: 10.6084/m9.figshare.20113592](https://doi.org/10.6084/m9.figshare.20113592) |
| 2 | NIH Movie Eye-Tracking (15 Hz) | 1A Eye Gaze external eval | `n = 99` (`36` ASD / `63` TD) | [DOI: 10.35092/yhjc.c.4741556](https://doi.org/10.35092/yhjc.c.4741556) |
| 3 | AV-ASD | 1B Movement & background | `48` clips (`18` stim / `18` bg / `12` aux) | [github.com/ShijianDeng/AV-ASD](https://github.com/ShijianDeng/AV-ASD) |
| 4 | SSBD+ (IIIT-B SARL) | 1B Movement arm-flapping | `15` single-person clips | [github.com/sarl-iiitb/ssbdplus-dataset](https://github.com/sarl-iiitb/ssbdplus-dataset) |
| 5 | StimASD | 1B Movement & toe-walking | `50` single-person clips (`35` stim / `15` toe) | [github.com/iris-zhaoyx/StimASD](https://github.com/iris-zhaoyx/StimASD) |
| 6 | AVSRT-Autism | 2 Child Audio RT calibration | `n = 409` (`171` ASD / `238` NT) | [DOI: 10.6084/m9.figshare.19706680](https://doi.org/10.6084/m9.figshare.19706680) |
| 7 | Children Speech Recording (Zenodo 200495) | 2 Child Audio TD `F0 IQR` norm | `62` voiced clips (of `671` WAVs) | [DOI: 10.5281/zenodo.200495](https://zenodo.org/records/200495) |
| 8 | ASDSpeech (Dinstein Lab) | Offline speech ADOS severity | `n = 136` train + `n = 61` T1/T2 | [github.com/Dinstein-Lab/ASDSpeech](https://github.com/Dinstein-Lab/ASDSpeech) |
| 9 | Dryad 3D Kinect + RGB Gait ASD vs TD | 3 Balance Beam RGB calibration | `n = 98` (`50` ASD / `48` TD) | [DOI: 10.5061/dryad.s7h44j150](https://doi.org/10.5061/dryad.s7h44j150) |
| 10 | The DREAM Dataset (SND snd1156-1) | Offline gaze + kinematics ADOS-G | `n = 61` ASD (`581` sessions) | [DOI: 10.5878/17p8-6k13](https://doi.org/10.5878/17p8-6k13) |

## Implementation Notes

The console backend (`src/senseguard/web/server.py`, `engine.py`) uses Starlette and Uvicorn with separate binary WebSocket video streaming (`/ws/video`) and JSON telemetry (`/ws`). This replaces an earlier Streamlit prototype that introduced full-script reruns during live tracking and 5-point gaze calibration.

Live station calibrators export `StandardScaler` and `LogisticRegression` parameters to plain JSON under `models/*_calibrator.json` and evaluate them in pure NumPy. Storing raw coefficients avoids `joblib` and `scikit-learn` version or architecture deserialization failures between Windows `x86_64` development hosts and Raspberry Pi `aarch64` deployments.

On Raspberry Pi 4B, three USB webcams and one contactless USB condenser microphone occupy all four USB ports under a shared 1.2 A rail limit. Driving the 5V 2A MPT-II 58 mm thermal printer (`src/senseguard/reporting/thermal_printer.py`) over Bluetooth Classic SPP (`/dev/rfcomm0`) with dedicated power avoids USB bus brownouts and leaves all four USB ports free for sensors.

All processing runs locally with no outbound network calls. Child intake fields use `autocomplete="off"` with ephemeral rotated input names (`src/senseguard/web/static/app.js`), paired with Chromium `--incognito` kiosk launch (`scripts/run_pi.sh`), so browser form autofill does not retain prior participants' names. Recordings save locally under station folders (`1A_Eye_Gaze/`, `1B_Movement/`, `2_Child_Audio/`, `3_Balance_Beam/`).

## Limitations & Clinical Scope

Calibrators are trained on separate public research cohorts rather than a single prospective pediatric cohort completing all four tasks together, so fusion weights and band cutoffs require prospective recalibration against ADOS-2. Auditory latency calibration maps spoken chime responses onto AVSRT button-press distributions, and balance posture calibration maps narrow-beam walking onto Dryad flat-floor gait trials.

Current prosody and motor norms target ages `2-6` years under controlled indoor lighting and low background noise. Institutional Review Board (IRB) approval and guardian consent are mandatory before clinical trials. On-device Raspberry Pi 4B FPS and thermal telemetry are collected via `scripts/bench_pi.py --live-camera 0` (the committed `data/benchmarks/hardware_bench.csv` currently records a Windows desktop synthetic smoke run only). See [docs/METHODOLOGY.md](docs/METHODOLOGY.md#5-limitations-and-clinical-translation-requirements) for full caveats.

## Repository Layout

```text
.github/workflows/ci.yml              Ubuntu CI (compileall, JS syntax, DOM parity, pytest)
CITATION.cff                          Academic citation metadata (GitHub "Cite this repository")
LICENSE                               MIT License
config/settings.yaml                  Hardware, signal processing, and fusion thresholds
data/datasets/paper_metrics_table.*   Committed 12-track ROC-AUC & bootstrap CI summary logs
data/datasets/calibration_report.json Aggregate calibration metadata (used by Examiner Proof)
docs/METHODOLOGY.md                   Fusion equations, 12-track ablation table, 10 dataset DOIs & caveats
docs/figures/                         Face-free UI screenshots, ROC-AUC and bootstrap CI figures
models/*_calibrator.json              Portable pure-NumPy calibrated scoring weights
scripts/                              Model fetcher, Pi setup/deploy, BT printer service, training/eval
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

`scripts/download_models.py` fetches the three frozen pretrained binaries (`face_landmarker.task`, `pose_landmarker_lite.task`, `silero_vad.onnx`), which are excluded from Git. Reproducing dataset calibration and paper figures requires placing the public cohorts cited in [docs/METHODOLOGY.md](docs/METHODOLOGY.md) under `data/datasets/` and running `scripts/train_from_datasets.py`, `scripts/eval_public_datasets.py`, and `scripts/generate_paper_figures.py`.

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

## Star History

<a href="https://www.star-history.com/#shimatta-ichigo/SenseGuard&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=shimatta-ichigo/SenseGuard&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=shimatta-ichigo/SenseGuard&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=shimatta-ichigo/SenseGuard&type=Date" />
 </picture>
</a>
