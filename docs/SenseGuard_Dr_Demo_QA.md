# SenseGuard v0.1.0 - Dr. Demo Commands & Q&A Cheat Sheet

*(Plain-text / WhatsApp-friendly reference for presenting to Assoc. Prof. Ir. Gs. Ts. Dr. Nik Mohd Zarifie bin Hashim)*

---

## 0. Laptop Demo Commands (Windows PowerShell, Works 100% Offline)

Start dashboard:
```powershell
cd C:\SenseGuard
.\.venv\Scripts\streamlit.exe run src\senseguard\dashboard\app.py --server.port 8501 --browser.gatherUsageStats false
```
Open browser: `http://localhost:8501`  
Stop dashboard: press `Ctrl + C` in PowerShell.  
Quick test check (optional, ~20s): `.\.venv\Scripts\pytest.exe -q` (expected: `36 passed`).

Quick pre-flight before entering Dr.'s room:
- Set laptop speaker volume ~60% (for Station 2's 3 chimes).
- Close Zoom/Teams/Camera apps so Webcam 0 is free.
- Sidebar: set Child ID and Age (`2-6`).
- Demo order: 1A Gaze (3-pt calibration + 15s trial) -> 1B Stimming (flapping vs calm) -> 2 Audio (3-chime 15s trial) -> 3 Balance (or Offline Replay with any of 159 real dataset clips) -> Compute Weighted Risk Fusion -> Download Printable 2-Page PDF.

---

## 1. "What model or AI do you use?"

**Short spoken answer:**
"We use a 3-tier hybrid architecture with 9 AI/ML models in total, designed to run real-time on a CPU-only Raspberry Pi 4B without overfitting small pediatric datasets."

**Tier 1: 3 Frozen Pre-Trained Neural Networks (Perception)**
1. MediaPipe FaceLandmarker (`face_landmarker.task`, 3.76 MB) - Station 1A: extracts 478 facial/iris landmarks + 4x4 3D head pose matrix.
2. MediaPipe PoseLandmarker Lite (`pose_landmarker_lite.task`, 5.78 MB) - Stations 1B & 3 (shared sequentially): extracts 33 full-body skeleton landmarks.
3. Silero VAD v5 ONNX (`silero_vad.onnx`, 2.20 MB) - Station 2: 16 kHz neural voice activity detector that separates real speech from claps/room noise (with automatic RMS fallback).

**Tier 2: 4 Live Supervised ML Calibrators (Portable JSON Logistic Regression)**
- `gaze_calibrator.json` (587 B)
- `stimming_calibrator.json` (1,159 B)
- `audio_rt_calibrator.json` (1,283 B, dual 3D + 1D)
- `balance_calibrator.json` (1,059 B)
- Each is `StandardScaler + balanced LogisticRegression`, exported as plain JSON weights and evaluated in pure NumPy (`<= 5.55e-17` exact parity with scikit-learn) so there are zero Python/NumPy pickle crashes between Windows and Raspberry Pi.

**Tier 3: 2 Offline Clinical Validation Models (Ridge Regression, NOT Run Live)**
- `asdspeech_severity_model.joblib` (8.89 KB)
- `dream_multimodal_ados_model.joblib` (2.29 KB)
- Used offline only to verify our speech and gaze+motion features correlate with clinical ADOS scores. Not run live because both cohorts contain zero typically developing (TD) control children.

**Explicitly Non-AI (Classical Signal Processing + Rule Fusion):**
- Librosa `pyin` pitch tracker (`120-600 Hz`, `expected_pitch_iqr_hz = 21.5 Hz`), `1.5-6.0 Hz` OLS-detrended FFT + autocorrelation, moving `+/-1.25 s` linear walking path baseline, and fixed decision-level fusion (`0.30 / 0.30 / 0.25 / 0.15`).

---

## 2. "How do you determine the skeleton (and face) and turn it into data output?"

**Pipeline: Pixels -> Landmarks -> Math -> 0-100 Score -> Fusion -> PDF/JSON**

1. **Single-Detector Capture:** OpenCV reads `640x480` frames. Only one MediaPipe vision detector is loaded in RAM at a time (`ActiveModelRunner`) to stay within Raspberry Pi 4B CPU limits.

2. **Station 1A (Eye Gaze, weight 0.30):**
   - `FaceLandmarker` tracks left iris (`474-477`) inside left eye corners (`362, 263`), right iris (`469-472`) inside right eye corners (`33, 133`), and head yaw/pitch from the 4x4 transformation matrix.
   - 3-point calibration (`Center`, `Left`, `Right`) records screen iris/angle bounds. Frames within `+/-22 deg` yaw, `+/-18 deg` pitch, and calibrated iris bounds count as on-screen.
   - Output: `social_gaze_ratio`, `aversion_count` (>=0.4 s look-aways), `longest_fixation_s`, `figshare_asd_prob`, and `risk_score = 100 * (1 - social_gaze_ratio)`.

3. **Station 1B (Stimming, weight 0.30):**
   - `PoseLandmarker Lite` outputs 33 keypoints; joints with visibility `< 0.30` are discarded.
   - Extracts 6 upper-body channels relative to shoulder midpoint: `left/right wrist (x, y)` and `nose (x, y)` (captures head-banging/bobbing).
   - Normalized by composite body scale (shoulder width / torso height / head distance) so sideways turns do not explode values; 9-frame rolling median strips background person swaps.
   - Resampled to `15 Hz`, linearly detrended in `3.0 s` Hann windows, gated by 4 simultaneous criteria: amplitude >= 0.25 body-widths, `1.5-6.0 Hz` band power >= 45%, 3-bin FFT peak concentration >= 0.38, and lagged autocorrelation >= 0.25 (episodes >= 2.0 s).
   - Output: `35% physics_risk + 65% calibrated_risk` (forced to `0` on calm motion with 0 episodes).

4. **Station 2 (Audio & Prosody, weight 0.25):**
   - 16 kHz USB mic records a `15 s` trial with 3 chimes (`1.0 s`, `5.5 s`, `10.0 s`).
   - Every chime window `[t_cue, t_cue + 450 ms + 80 ms]` is echo-blanked so speaker chimes cannot self-trigger a false `0 ms` delay or corrupt pitch.
   - Silero VAD (`>= 0.45`) + adaptive RMS noise floor detect sustained speech onset (`>= 80 ms`) to compute median latency, latency IQR, and miss rate (`60%` weight via `max(risk_1d, risk_3d)` so uniformly slow 3/3 responses are never under-scored).
   - Voiced speech goes to Librosa `pyin` (`120-600 Hz`) to measure pitch spread `f0_iqr_hz` against the `21.5 Hz` normal child median (`40%` weight).

5. **Station 3 (Balance & Gait, weight 0.15):**
   - `PoseLandmarker Lite` tracks shoulders (`11, 12`), elbows (`13, 14`), wrists (`15, 16`), hips (`23, 24`), knees (`25, 26`), and ankles (`27, 28`) with aspect-ratio correction (`width / height`).
   - Moving `+/-1.25 s` OLS path baseline removes smooth forward walking to measure true lateral hip sway, shoulder tilt, and ankle step-offs (`65%` weight).
   - Blended with 4 sensor-invariant arm-guard posture features (`elbow_angle_mean`, `elbow_asym_mean`, `wrist_height_mean`, `arm_spread_std`, `35%` weight).

6. **Fusion & Final Output:**
   - `R_total = sum(w_i * S_i) / sum(w_i)` strictly across completed stations only.
   - Bands: `0-33` Low Risk, `34-66` Medium Risk, `67-100` High Risk.
   - Exports both raw `.json` and a printable **2-page A4 PDF** (Page 1 parent/teacher plain-English summary + bar chart; Page 2 quantitative technical appendix).

---

## 3. "How do you train your model?"

**Key point to clarify immediately:**
- We did **NOT** train MediaPipe or Silero VAD from scratch; they are frozen pre-trained perception models.
- We **DID** train the 4 live Tier 2 logistic calibrators and 2 offline Tier 3 Ridge regressors (`scripts/train_from_datasets.py`) across **10 public datasets** using strict leak-free cross-validation (zero child/video overlap, zero augmented copies):

1. **Station 1A Gaze (`gaze_calibrator.json`):**
   - Trained on Figshare 20113592 (`n = 57`: 27 ASD, 30 TD) -> 5-fold `ROC-AUC = 0.809 [0.684, 0.914]`, Sens `0.741`, Spec `0.800`.
   - External check on NIH 15 Hz movie eye-tracking (`n = 99`) -> `ROC-AUC = 0.698 [0.580, 0.809]`.
2. **Station 1B Stimming (`stimming_calibrator.json`):**
   - Trained on 6 physiological FFT/ACF features (excluding `detection_ratio` to block occlusion shortcuts) across `86` single-person clips (AV-ASD + SSBD+ + StimASD: `68` pos, `18` neg).
   - 5-fold video-ID `StratifiedGroupKFold` -> `ROC-AUC = 0.740 [0.616, 0.848]` (up from `0.691` raw physics), Spec `0.944`.
3. **Station 2 Audio (`audio_rt_calibrator.json` + Zenodo norm + ASDSpeech):**
   - AVSRT-Autism (`n = 409`: 171 ASD, 238 NT): 3-chime 3D model `[median_rt_ratio, iqr_rt_ratio, miss_rate]` -> 5-fold `ROC-AUC = 0.664 [0.610, 0.717]` (up from `0.587` for 1-chime).
   - Zenodo 200495 (`n = 62` voiced normal child clips at 16 kHz): anchored `expected_pitch_iqr_hz = 21.5 Hz`, raising normal-child Low-Risk specificity from `55.6%` to `75.8%`.
   - Dinstein-Lab ASDSpeech (offline severity, `n = 136` train + `122` unseen T1/T2 holdout): 5-fold ADOS `r = 0.512`; holdout T2 `r = 0.630` (MAE `3.48`).
4. **Station 3 Balance (`balance_calibrator.json`):**
   - Dryad Gait (`n = 98` original non-augmented children: 50 ASD, 48 TD; `augmentation/1..7` strictly excluded).
   - Naive 8-feature Kinect-to-RGB transfer failed (`AUC = 0.319`) because knee/trunk/ankle angles flip sign between 3D depth and 2D webcam. Auditing across both sensors isolated 4 sensor-invariant arm-guard features -> RGB MediaPipe 5-fold `ROC-AUC = 0.670 [0.553, 0.789]` (vs. `0.516` flat-floor physics), Kinect v2 `0.734`, cross-sensor transfer `0.635 / 0.660`.
5. **Multimodal 1A+1B Validation (`DREAM`):**
   - Offline child-level 5-fold Ridge on `61` ASD children (`581` sessions): Combined 1A+1B ADOS Total (`r = +0.234`) outperformed Gaze-only (`+0.205`) and Kinematics-only (`+0.182`).

---

## 4. Other Likely Questions from Dr.

**Q: Why didn't you train a deep CNN / YOLO / LSTM end-to-end?**
A: Public pediatric ASD cohorts have only 57 to 409 subjects per modality, and our target device is a CPU-only Raspberry Pi 4B without a GPU. Deep video networks overfit backgrounds/lighting on small cohorts and run too slowly on Pi CPU. Separating frozen MediaPipe geometry from L2-regularized Logistic Regression keeps inference real-time, background-invariant, and explainable.

**Q: Why is your ROC-AUC 0.66 to 0.81 instead of 95%+ like some online papers?**
A: Many 95%+ papers split frames from the same child or augmented copies across train and test folds. We excluded all Dryad augmentation folders, grouped stimming CV by source video ID, and enforced zero subject overlap. All 4 deployed live calibrators have their entire 95% bootstrap CI strictly above `0.50` chance, and combining 4 independent stations reduces single-station false alarms.

**Q: Why are the stations called 1A, 1B, 2, 3 instead of 1, 2, 3, 4?**
A: It matches our signed FTKEK proposal's 3-station physical room layout: Physical Station 1 uses one monitor + Camera 0 for two sequential tasks (1A Gaze, then 1B Stimming), Physical Station 2 uses the USB mic/speaker (2), and Physical Station 3 uses the balance beam + Camera 1 (3).

**Q: What if a child refuses one station or walks out of frame?**
A: Quality gates mark that station `Incomplete` (`risk_score = None`) instead of outputting a fake `0`. Fusion renormalizes weights strictly over completed stations and displays a partial-screening caution banner on both the dashboard and PDF report.

**Q: Why are the fusion weights (0.30, 0.30, 0.25, 0.15) fixed instead of machine-learned?**
A: No open pediatric dataset records all 4 tasks on the same children simultaneously. Training a meta-classifier on stitched synthetic subjects would fabricate artificial correlations. Fixed weights prioritize core DSM-5 social/communication and repetitive markers (`0.30 / 0.30 / 0.25`) plus motor balance (`0.15`), with pairwise multimodal improvement verified on DREAM (`1A+1B`).

**Q: Why JSON instead of standard `.joblib` pickle files?**
A: Pickle files trained on Windows (Python 3.14 / NumPy 2.5.5) fail to load on Raspberry Pi OS (Python 3.11 / NumPy 1.x) due to `numpy._core` ABI breaks. Pure-NumPy JSON weights eliminate pickle incompatibility with `<= 5.55e-17` difference from scikit-learn.

**Q: Why didn't you test on real autistic children?**
A: Recruiting pediatric clinical subjects requires formal medical ethics clearance outside an undergraduate IDP scope. We validate using 10 anonymized public clinical datasets plus scripted team-acted simulated trials (`scripts/eval_simulated_sessions.py`), and clearly state SenseGuard is a non-diagnostic screening aid only.

**Q: What remains once the Raspberry Pi 4B and balance beam arrive?**
A: All Pi scripts (`setup_pi.sh`, `run_pi.sh`), portable JSON models, HDMI `mpv` stimulus controller, and `36/36` tests are complete. Remaining Phase B hardware tasks are: (1) log real Pi 4B FPS, RAM, temperature, and throttle flags via `bench_pi.py --live-camera 0`; (2) calibrate `beam_half_width_norm` on the RM 35 pine-wood/brick beam; and (3) run 30+ scripted Low/Medium/High simulated trials through `eval_simulated_sessions.py`.
