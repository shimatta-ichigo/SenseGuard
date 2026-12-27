# SenseGuard Methodology, Calibration, and Clinical Scope

> **Clinical Governance Notice:** SenseGuard is a non-invasive behavioral screening research prototype only. It does **not** diagnose Autism Spectrum Disorder (ASD) and must not substitute for standardized clinical evaluation (e.g., ADOS-2, ADI-R, multidisciplinary developmental assessment).

## 1. Three-Tier Hybrid Edge Architecture

Training end-to-end deep neural networks directly on small pediatric cohorts risks severe overfitting and exceeds the compute envelope of a CPU-only Raspberry Pi 4 Model B (`aarch64`, 8 GB RAM). SenseGuard separates perception from domain calibration across three explicit tiers:

1. **Tier 1: Frozen Pretrained Edge Perception (3 Models)**
   - `MediaPipe FaceLandmarker` (`face_landmarker.task`, float16): extracts 478 facial/iris landmarks and a 4x4 3D head pose transformation matrix for Station 1A.
   - `MediaPipe PoseLandmarker Lite` (`pose_landmarker_lite.task`, float16): extracts 33 full-body skeletal landmarks sequentially across Station 1B (front desk upper-body) and Station 3 (synchronized front and side balance cameras).
   - `Silero VAD v5` (`silero_vad.onnx`, ONNX Runtime CPU): 16 kHz neural voice activity detector distinguishing child vocalizations from hand claps and ambient room noise (with automatic adaptive RMS fallback).
2. **Tier 2: Portable Supervised Calibration Layer (4 Live JSON Calibrators)**
   - Each station maps engineered physiological and kinematic biomarkers into a standardized `0-100` risk scale via `StandardScaler + LogisticRegression(class_weight="balanced")`.
   - Trained parameters are exported to portable plain-JSON files (`models/gaze_calibrator.json`, `models/stimming_calibrator.json`, `models/audio_rt_calibrator.json`, `models/balance_calibrator.json`) and evaluated in pure NumPy (`<= 1e-12` numerical parity against `scikit-learn`), eliminating cross-architecture pickle incompatibilities between Windows development hosts and Raspberry Pi `aarch64` deployments.
3. **Tier 3: Offline Clinical Severity Validation (2 Non-Live Ridge Regressors)**
   - `asdspeech_severity_model.joblib` (ASDSpeech longitudinal speech severity vs. ADOS scores, `n = 136` training + `n = 61` T1/T2 longitudinal holdout).
   - `dream_multimodal_ados_model.joblib` (DREAM robot/human therapy multi-modal gaze + upper-body kinematics vs. ADOS-G, `n = 61` ASD children across 581 evaluated sessions).

## 2. Decision-Level Renormalized Late Fusion

Each completed station $i \in \{\text{gaze}, \text{stimming}, \text{audio}, \text{balance}\}$ outputs a bounded scalar risk score $r_i \in [0, 100]$ and tracking confidence $c_i \in [0, 1]$. Nominal clinical weights prioritize DSM-5 core social-communication and repetitive-behavior domains (85% combined) alongside postural motor support (15%):

$$w_{\text{gaze}} = 0.30, \quad w_{\text{stimming}} = 0.30, \quad w_{\text{audio}} = 0.25, \quad w_{\text{balance}} = 0.15$$

When only a subset $S \subseteq \{1, 2, 3, 4\}$ of stations completes with sufficient tracking validity (common with young toddlers), weights are renormalized strictly over completed stations rather than imputing zero risk:

$$R_{\text{fused}} = \frac{\sum_{i \in S} w_i \, r_i}{\sum_{i \in S} w_i}$$

The fused score maps to three interpretable risk bands: **Low Risk** (`0.0-33.0%`), **Medium Risk** (`33.1-66.0%`), and **High Risk** (`66.1-100.0%`). Quality notices are emitted automatically whenever $|S| < 4$, any station confidence drops below `0.50`, or participant age falls outside the preschool calibration norm (`2-6` years).

## 3. Per-Station Signal Extraction and Calibration

### Station 1A: Eye Gaze Tracking (30%)

A hands-free two-stage calibration locks face framing inside a camera-synced outline, then fits a decoupled 3-parameter per-axis 2D affine screen mapping across 5 X-layout calibration targets (center + 4 corners) combining relative iris displacement with head yaw/pitch (`-rel_pitch` under MediaPipe OpenGL `+Y = up` coordinates), gated by per-axis reprojection error checks. During the screening trial, off-screen gaze aversion ratio, aversion episode count, and longest sustained fixation are logged, and on-screen fixation ratio is scored by the deployed 1D logistic calibrator (`model_1d` in `models/gaze_calibrator.json`, `AUC 0.8086`), while the 3-feature eye-tracker model (`AUC 0.8185`) is retained as an offline benchmark reference.

### Station 1B: Repetitive Upper-Body Movement (30%)

Skeletal wrist, elbow, and head trajectories are normalized by torso scale to remain invariant to camera distance. Sliding 3.0 s windows (0.5 s hop) compute bandpass spectral power in the `1.5-6.0 Hz` stereotypy band, periodicity ratio, spectral peak concentration, autocorrelation, and episode duration (`>= 2.0 s`), feeding a GroupKFold-calibrated logistic model (`models/stimming_calibrator.json`).

### Station 2: Contactless Child Auditory Response and Prosody (25%)

Three gentle software-logged chimes (`t0 = 1.0 s, 5.5 s, 10.0 s`) are played while recording through a tabletop USB condenser microphone. Acoustic chime echo is blanked (`cue_duration + 80 ms` guard) before `Silero VAD v5` extracts speech onset latency and miss rate across cues (`[median_delay_ratio, iqr_delay_ratio, miss_rate]`, scored by `model_3d` in `models/audio_rt_calibrator.json`, with `model_1d` retained for single-cue replay). Vocal pitch modulation (`F0 IQR` via `librosa.pyin` over `120-600 Hz`) is anchored against typically developing child speech norms (`Zenodo 200495`, `n = 62` voiced 16 kHz clips, calibrated expected median `F0 IQR = 21.5 Hz`, achieving `75.8%` TD low-risk specificity). Latency (`0.60`) and prosody (`0.40`) combine into the station risk score.

### Station 3: Dual-Camera Postural Balance Beam (15%)

Synchronized front (`Cam 2`) and side (`Cam 4`) RGB streams at `640x480 @ 15 fps` (Raspberry Pi 4B thermal-safe profile) track lateral hip sway standard deviation, shoulder tilt, beam step-offs, and four sensor-invariant arm-guard posture biomarkers (`elbow_angle_mean`, `elbow_asym_mean`, `wrist_height_mean`, `arm_spread_std`) calibrated on RGB MediaPipe extractions from the Dryad ASD/TD gait dataset (`models/balance_calibrator.json`).

## 4. Public Dataset Cross-Validation and Ablation Results

All metrics below are reproduced directly by `scripts/train_from_datasets.py`, `scripts/eval_public_datasets.py`, and `scripts/generate_paper_figures.py` (logged in [data/datasets/paper_metrics_table.csv](../data/datasets/paper_metrics_table.csv) and [data/datasets/calibration_report.json](../data/datasets/calibration_report.json)):

| Station | Track / Ablation | Subjects / Clips (`+` / `-`) | ROC-AUC | 95% Bootstrap CI | Youden Sens / Spec | Youden F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1A. Eye Gaze | Figshare 20113592 (1D Fixation Ratio, Deployed) | 57 (27 / 30) | `0.8086` | `0.684-0.914` | `0.741` / `0.800` | `0.755` |
| 1A. Eye Gaze | Figshare 20113592 (3-Feature Multi, Ref.) | 57 (27 / 30) | `0.8185` | `0.693-0.925` | `0.741` / `0.867` | `0.784` |
| 1A. Eye Gaze | NIH Movie Eye-Tracking (15 Hz External) | 99 (36 / 63) | `0.6975` | `0.580-0.809` | `0.528` / `0.873` | `0.603` |
| 1B. Movement | AV-ASD + SSBD+ + StimASD (Raw Physics) | 86 (68 / 18) | `0.6908` | `0.576-0.787` | `0.485` / `0.889` | `0.641` |
| 1B. Movement | AV-ASD + SSBD+ + StimASD (GroupKFold Cal.) | 86 (68 / 18) | `0.7402` | `0.616-0.848` | `0.529` / `0.944` | `0.686` |
| 2. Child Audio | AVSRT-Autism (1-Chime 1D Delay) | 409 (171 / 238) | `0.5869` | `0.531-0.643` | `0.480` / `0.685` | `0.500` |
| 2. Child Audio | AVSRT-Autism (3-Chime RT + IQR + Miss) | 409 (171 / 238) | `0.6638` | `0.610-0.717` | `0.661` / `0.622` | `0.604` |
| 3. Balance | Dryad Gait (Raw Flat-Floor Physics) | 98 (50 / 48) | `0.5156` | `0.403-0.631` | `0.960` / `0.188` | `0.701` |
| 3. Balance | Dryad Gait (RGB MediaPipe Deployed) | 98 (50 / 48) | `0.6704` | `0.553-0.789` | `0.660` / `0.813` | `0.717` |
| 3. Balance | Dryad Gait (Kinect v2 3D Upper Bound) | 98 (50 / 48) | `0.7338` | `0.630-0.832` | `0.540` / `0.938` | `0.675` |
| 3. Balance | Dryad Cross-Sensor (`Kinect -> RGB`) | 98 (50 / 48) | `0.6346` | `0.522-0.751` | `0.640` / `0.688` | `0.660` |
| 3. Balance | Dryad Cross-Sensor (`RGB -> Kinect`) | 98 (50 / 48) | `0.6596` | `0.545-0.775` | `0.400` / `0.979` | `0.563` |

### Offline Clinical Severity Validation (Within-ASD Cohorts)

- **ASDSpeech (Dinstein Lab, `n = 136` training + `n = 61` longitudinal holdout):** 5-fold CV ADOS Pearson `r = 0.5115` (`MAE = 4.142`), Social Affect `r = 0.5423` (`MAE = 3.394`); independent longitudinal holdout achieved `r = 0.4605` at T1 and `r = 0.6297` (`MAE = 3.483`) at T2.
- **DREAM Multi-Modal Therapy Dataset (`n = 61` ASD children, 581 sessions, age `34-76` months):** Combining gaze and upper-body kinematics improved 5-fold ADOS total correlation (`r = 0.2344`, `MAE = 2.861`) over gaze-only (`r = 0.2053`) or kinematics-only (`r = 0.1816`), with significant univariate correlations for median wrist speed vs. ADOS total (`r = 0.3206, p = 0.0118`) and eye-head divergence (`r = 0.2661, p = 0.0382`).

## 5. Limitations and Clinical Translation Requirements

1. **Proxy Public-Dataset Calibration:** Individual station calibrators are trained on heterogeneous public research cohorts rather than a single prospectively collected multi-modal clinical cohort performing all four tasks sequentially on the same children.
2. **Modality Gaps in Proxy Tasks:** AVSRT measures auditory button-press latency rather than spoken name-call response, and Dryad captures flat-floor walking rather than elevated narrow-beam walking; live fusion thresholds therefore require prospective clinical recalibration.
3. **Age and Demographic Scope:** Acoustic prosody and kinematic priors target early childhood (`2-6` years) and do not adjust for sex-specific adult vocal pitch or co-occurring motor/hearing conditions.
4. **Environmental Sensitivity:** Webcam gaze tracking and contactless audio depend on stable front lighting, controlled background noise, and cooperative framing; automatic confidence gating flags low-quality trials rather than forcing predictions.
5. **Governance Prerequisite:** Formal Institutional Review Board (IRB) approval, guardian informed consent, and prospective clinical sensitivity/specificity validation against ADOS-2 are mandatory before any clinical deployment.

## 6. Open Public Datasets and Reproducibility Sources

Raw third-party datasets (`~8.93 GB` total) are intentionally excluded from Git to respect third-party human-subjects redistribution licenses and GitHub file size limits. Only the trained portable calibrators (`models/*_calibrator.json`) and aggregate evaluation logs (`data/datasets/paper_metrics_table.{csv,json}`, `data/datasets/calibration_report.json`) are committed. `scripts/train_from_datasets.py` automatically downloads the open-access cohorts below (Dryad `Dataset-2.rar` requires manual download and extraction under `data/datasets/dryad_kinect/Dataset/`):

| # | Dataset | Station / Role | Evaluated Cohort | Local Subfolder | Source / DOI |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | Eye-Tracking ASD (Figshare 20113592) | 1A Eye Gaze calibration (`gaze_calibrator.json`) | `n = 57` (`27` ASD / `30` TD) | `data/datasets/eyetracking_figshare/` | [DOI: 10.6084/m9.figshare.20113592](https://doi.org/10.6084/m9.figshare.20113592) |
| 2 | NIH Movie Eye-Tracking (15 Hz) | 1A Eye Gaze external webcam-rate validation | `n = 99` (`36` ASD / `63` TD) | `data/datasets/nih_eyetracking/` | [DOI: 10.35092/yhjc.c.4741556](https://doi.org/10.35092/yhjc.c.4741556) |
| 3 | AV-ASD | 1B Movement calibration & negative background clips | `48` clips (`18` stim + `18` bg + `12` aux) | `data/datasets/av_asd_clips/` | [github.com/ShijianDeng/AV-ASD](https://github.com/ShijianDeng/AV-ASD) |
| 4 | SSBD+ (IIIT-B SARL) | 1B Movement arm-flapping clips (`stimming_calibrator.json`) | `15` single-person clips | `data/datasets/ssbd_plus_clips/` | [github.com/sarl-iiitb/ssbdplus-dataset](https://github.com/sarl-iiitb/ssbdplus-dataset) |
| 5 | StimASD | 1B Movement (flapping, headbanging, rocking) & toe-walking eval | `50` single-person clips (`35` stim + `15` toe) | `data/datasets/stimasd/` | [github.com/iris-zhaoyx/StimASD](https://github.com/iris-zhaoyx/StimASD) |
| 6 | AVSRT-Autism | 2 Child Audio reaction-time calibration (`audio_rt_calibrator.json`) | `n = 409` (`171` ASD / `238` NT) | `data/datasets/avsrt_autism/` | [DOI: 10.6084/m9.figshare.19706680](https://doi.org/10.6084/m9.figshare.19706680) |
| 7 | Children Speech Recording (Zenodo 200495) | 2 Child Audio TD vocal pitch (`F0 IQR = 21.5 Hz`) anchor at 16 kHz | `62` voiced clips (of `671` WAVs) | `data/datasets/zenodo_child_speech/` | [DOI: 10.5281/zenodo.200495](https://zenodo.org/records/200495) |
| 8 | ASDSpeech (Dinstein Lab) | Tier 3 offline within-ASD speech severity vs. ADOS | `n = 136` train + `n = 61` T1/T2 | `data/datasets/asdspeech/` | [github.com/Dinstein-Lab/ASDSpeech](https://github.com/Dinstein-Lab/ASDSpeech) |
| 9 | Dryad 3D Kinect + RGB Gait ASD vs TD | 3 Balance Beam RGB MediaPipe calibration & cross-sensor eval | `n = 98` (`50` ASD / `48` TD) | `data/datasets/dryad_kinect/` | [DOI: 10.5061/dryad.s7h44j150](https://doi.org/10.5061/dryad.s7h44j150) |
| 10 | The DREAM Dataset (SND snd1156-1) | Tier 3 offline within-ASD gaze + upper-body kinematics vs. ADOS-G | `n = 61` ASD (`581` evaluated sessions) | `data/datasets/dream/` | [DOI: 10.5878/17p8-6k13](https://doi.org/10.5878/17p8-6k13) |

## 7. Key References and Dataset DOIs

- Jones, W., & Klin, A. (2013). Attention to eyes is present but in decline in 2-6-month-old infants later diagnosed with autism. *Nature*, 504, 427-431. DOI: `10.1038/nature12715`
- Cilia, F., Carette, R., Elbattah, M., Guerin, J.-L., & Dequen, G. (2022). Eye-Tracking Dataset to Support the Research on Autism Spectrum Disorder. Figshare. DOI: `10.6084/m9.figshare.20113592`
- NIH Figshare Movie Eye-Tracking Dataset (15 Hz). DOI: `10.35092/yhjc.c.4741556`
- Deng, S., et al. AV-ASD: Audio-Visual Autism Spectrum Disorder Behavioral Dataset. https://github.com/ShijianDeng/AV-ASD
- IIIT-Bangalore SARL. SSBD+ (Self-Stimulatory Behaviour Dataset Plus). https://github.com/sarl-iiitb/ssbdplus-dataset
- Zhao, Y., et al. StimASD: Single-Person Stereotypy Behavioral Video Annotations. https://github.com/iris-zhaoyx/StimASD
- Bazarevsky, V., et al. (2020). BlazePose: On-device Real-time Body Pose Tracking. `arXiv:2006.10204`
- Ablavatski, A., et al. (2020). Real-time Pupil Tracking from Monocular Video for Digital Puppetry (MediaPipe Iris). `arXiv:2006.11341`
- Billing, E., et al. (2020). The DREAM Dataset: Supporting a data-driven study of autism spectrum disorder and robot enhanced therapy. DOI: `10.5878/17p8-6k13`
- Crosse, M. J., et al. (2022). Linear modeling of neurophysiological responses to speech and other continuous stimuli / AVSRT-Autism. *Communications Biology*, 5:601. DOI: `10.1038/s42003-022-03519-1`; Dataset DOI: `10.6084/m9.figshare.19706680`
- Children Speech Recording Dataset (English Child Speech WAV Corpus). Zenodo. DOI: `10.5281/zenodo.200495` (https://zenodo.org/records/200495)
- Eni, M., et al. (2025). Estimating autism severity from speech recordings (ASDSpeech). *Translational Psychiatry*, 15(1). DOI: `10.1038/s41398-025-03233-6`; Code/Data: https://github.com/Dinstein-Lab/ASDSpeech
- Mauch, M., & Dixon, S. (2014). pYIN: A fundamental frequency estimator using probabilistic threshold distributions. *IEEE ICASSP*. DOI: `10.1109/ICASSP.2014.6853678`
- AbdulRahman, S. A., Hadi, M., & Rajihy, Y. (2020). Dryad 3D Kinect Gait & Full Body Movement ASD vs TD Dataset. DOI: `10.5061/dryad.s7h44j150`
- Baltrusaitis, T., Ahuja, C., & Morency, L.-P. (2019). Multimodal Machine Learning: A Survey and Taxonomy. *IEEE TPAMI*, 41(2), 423-443. DOI: `10.1109/TPAMI.2018.2798607`
- Perochon, S., et al. (2023). Early detection of autism using digital behavioral phenotyping. *Nature Medicine*, 29(10), 2489-2497. DOI: `10.1038/s41591-023-02574-3`
- Robins, D. L., et al. (2014). Validation of the Modified Checklist for Autism in Toddlers, Revised with Follow-Up (M-CHAT-R/F). *Pediatrics*, 133(1), 37-45. DOI: `10.1542/peds.2013-1813`
