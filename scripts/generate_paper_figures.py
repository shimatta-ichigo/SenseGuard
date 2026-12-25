"""Compute out-of-fold ROC curves, 95% bootstrap CIs, confusion tables, and 300-DPI paper figures.

Evaluates all four calibrated SenseGuard screening stations against cached public datasets,
caches out-of-fold (y_true, y_score) predictions to data/datasets/oof_predictions.json for
instant re-plotting, exports paper_metrics_table.{csv,json}, and generates publication-grade
IEEE/journal figures under docs/figures/.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from senseguard.config import load_config  # noqa: E402
from senseguard.modules.balance import (  # noqa: E402
    BALANCE_CAL_FEATURE_NAMES,
    extract_balance_arm_posture_features,
    score_balance_sequence,
)
from senseguard.modules.pose_utils import (  # noqa: E402
    extract_pose_frames_from_video,
    pose_frames_from_kinect_v2_xlsx,
)
from senseguard.modules.stimming import score_pose_sequence  # noqa: E402
from train_from_datasets import read_xlsx_rows  # noqa: E402

PRIMARY_SLATE = "#1F4E79"
SECONDARY_GRAY = "#5A5A5A"
TERTIARY_SLATE = "#6C8EAD"
LIGHT_GRID = "#D9D9D9"


def _resolve_serif_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "DejaVu Serif", "Liberation Serif"):
        if name in installed:
            return name
    return "serif"


def _collect_gaze_oof(datasets_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute exact 5-fold OOF predictions for Figshare 20113592 (1D & 3D) and NIH 15 Hz."""
    fig_zip = datasets_dir / "eyetracking_figshare" / "Eye-Tracking Dataset.zip"
    nih_td = datasets_dir / "nih_eyetracking" / "RawEyetrackingTD.mat"
    nih_asd = datasets_dir / "nih_eyetracking" / "RawEyetrackingASD.mat"

    with zipfile.ZipFile(fig_zip) as zf:
        meta_txt = (
            zf.read("Eye-Tracking Dataset/Metadata_Participants.csv")
            .decode("utf-8", errors="replace")
            .splitlines()
        )
        meta = {r["ParticipantID"].strip(): r for r in csv.DictReader(meta_txt)}
        p_stats: dict[str, dict[str, Any]] = {}
        for tf in sorted(n for n in zf.namelist() if n.endswith(".csv") and "Eye-tracking Output/" in n):
            with zf.open(tf) as fh:
                for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
                    pid = row.get("Participant", "").strip()
                    if not pid or pid == "-":
                        continue
                    st = p_stats.setdefault(pid, {"n": 0, "fix": 0, "xs": [], "ys": [], "tr": []})
                    st["n"] += 1
                    if row.get("Category Right", "").strip() == "Fixation":
                        st["fix"] += 1
                    try:
                        x = float(row.get("Point of Regard Right X [px]", ""))
                        y = float(row.get("Point of Regard Right Y [px]", ""))
                        if np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0:
                            st["xs"].append(x)
                            st["ys"].append(y)
                    except Exception:
                        pass
                    try:
                        tr = float(row.get("Tracking Ratio [%]", ""))
                        if np.isfinite(tr):
                            st["tr"].append(tr)
                    except Exception:
                        pass

    X1_list, Xf_list, y_list = [], [], []
    for pid, r in meta.items():
        if pid not in p_stats:
            continue
        st = p_stats[pid]
        fix_r = st["fix"] / max(st["n"], 1)
        tr_r = float(np.median(st["tr"])) / 100.0 if st["tr"] else fix_r
        disp = float(np.hypot(np.std(st["xs"]), np.std(st["ys"]))) if len(st["xs"]) > 10 else 300.0
        X1_list.append([fix_r])
        Xf_list.append([fix_r, tr_r, disp])
        y_list.append(1 if r["Class"].strip() == "ASD" else 0)

    X1 = np.asarray(X1_list, dtype=np.float64)
    Xf = np.asarray(Xf_list, dtype=np.float64)
    yf = np.asarray(y_list, dtype=np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_1d = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))])
    pipe_f = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))])
    p_fig_1d = cross_val_predict(pipe_1d, X1, yf, cv=cv, method="predict_proba")[:, 1]
    p_fig_multi = cross_val_predict(pipe_f, Xf, yf, cv=cv, method="predict_proba")[:, 1]

    td_mat = loadmat(str(nih_td))["eyeMovements"][:, :, :, ::66]
    asd_mat = loadmat(str(nih_asd))["eyeMovementsASD"][:, :, :, ::66]

    def _nih_feats(arr: np.ndarray) -> np.ndarray:
        rows_out = []
        for s in range(arr.shape[0]):
            disps, vels, fixs, valids = [], [], [], []
            for m in range(arr.shape[1]):
                hx, hy = arr[s, m, 0], arr[s, m, 1]
                ok = np.isfinite(hx) & np.isfinite(hy)
                valids.append(float(ok.mean()))
                if ok.sum() > 20:
                    vx, vy = hx[ok], hy[ok]
                    disps.append(float(np.hypot(np.std(vx), np.std(vy))))
                    steps = np.hypot(np.diff(vx), np.diff(vy))
                    if len(steps) > 5:
                        vels.append(float(np.median(steps)))
                        fixs.append(float((steps < 25.0).mean()))
            rows_out.append([
                float(np.median(disps)) if disps else 0.0,
                float(np.median(vels)) if vels else 0.0,
                float(np.median(fixs)) if fixs else 0.0,
                float(np.mean(valids)),
            ])
        return np.asarray(rows_out, dtype=np.float64)

    X_nih = np.vstack([_nih_feats(asd_mat), _nih_feats(td_mat)])
    y_nih = np.asarray([1] * asd_mat.shape[0] + [0] * td_mat.shape[0], dtype=np.int64)
    p_nih = cross_val_predict(pipe_f, X_nih, y_nih, cv=cv, method="predict_proba")[:, 1]

    return {
        "gaze_figshare_1d": {
            "station": "Station 1A: Eye Gaze",
            "label": "Figshare 20113592 (1D Fixation Ratio)",
            "is_prob": True,
            "y_true": yf.tolist(),
            "y_score": p_fig_1d.tolist(),
        },
        "gaze_figshare_multi": {
            "station": "Station 1A: Eye Gaze",
            "label": "Figshare 20113592 (3-Feature Multi)",
            "is_prob": True,
            "y_true": yf.tolist(),
            "y_score": p_fig_multi.tolist(),
        },
        "gaze_nih_15hz": {
            "station": "Station 1A: Eye Gaze",
            "label": "NIH Movie Eye-Tracking (15 Hz)",
            "is_prob": True,
            "y_true": y_nih.tolist(),
            "y_score": p_nih.tolist(),
        },
    }


def _collect_audio_oof(datasets_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute exact 5-fold OOF predictions for AVSRT-Autism 1D and 3D models."""
    avsrt_dir = datasets_dir / "avsrt_autism"
    zip_path = avsrt_dir / "AVSRT_Autism_data.zip"
    info_path = avsrt_dir / "AVSRT_Autism_subject_info.xlsx"

    subjects = read_xlsx_rows(info_path)
    X_rows: list[list[float]] = []
    y_labels: list[int] = []
    nt_rts: list[float] = []

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for subj in subjects:
            sid = subj.get("Subject", "")
            grp = subj.get("Group", "")
            if not sid or grp not in ("1", "2"):
                continue
            mat_name = f"data/sub_{sid}.mat"
            if mat_name not in names:
                continue
            mat = loadmat(zf.open(mat_name))
            rts = mat["RTs"].ravel().astype(np.float64)
            conds = mat["conds"].ravel()
            aud_all = rts[conds == 4]
            aud_valid = aud_all[np.isfinite(aud_all) & (aud_all > 50.0) & (aud_all < 3000.0)]
            if len(aud_valid) < 10:
                continue
            med_rt = float(np.median(aud_valid))
            iqr_rt = float(np.percentile(aud_valid, 75) - np.percentile(aud_valid, 25))
            miss_rate = float(1.0 - len(aud_valid) / max(len(aud_all), 1))
            is_asd = 1 if grp == "2" else 0
            X_rows.append([med_rt, iqr_rt, miss_rate])
            y_labels.append(is_asd)
            if not is_asd:
                nt_rts.append(med_rt)

    X_raw = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_labels, dtype=np.int64)
    nt_median_ms = float(np.median(nt_rts))
    X_ratio = np.column_stack(
        [
            X_raw[:, 0] / max(nt_median_ms, 1.0),
            X_raw[:, 1] / max(nt_median_ms, 1.0),
            X_raw[:, 2],
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_1d = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))])
    pipe_3d = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))])
    p_1d = cross_val_predict(pipe_1d, X_ratio[:, :1], y, cv=cv, method="predict_proba")[:, 1]
    p_3d = cross_val_predict(pipe_3d, X_ratio, y, cv=cv, method="predict_proba")[:, 1]

    return {
        "audio_avsrt_1d": {
            "station": "Station 2: Audio RT",
            "label": "AVSRT-Autism (1-Chime 1D Delay)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": p_1d.tolist(),
        },
        "audio_avsrt_3d": {
            "station": "Station 2: Audio RT",
            "label": "AVSRT-Autism (3-Chime RT+IQR+Miss)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": p_3d.tolist(),
        },
    }


def _collect_stimming_oof(datasets_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute exact StratifiedGroupKFold OOF predictions across the 86 stimming benchmark clips."""
    cfg = load_config()
    av_dir = datasets_dir / "av_asd_clips"
    ssbd_dir = datasets_dir / "ssbd_plus_clips"
    stim_dir = datasets_dir / "stimasd"

    stim_sources = [
        (1, sorted((av_dir / "stimming").glob("*.mp4"))),
        (1, sorted((ssbd_dir / "armflapping").glob("*.mp4"))),
        (1, sorted((stim_dir / "armflapping").glob("*.mp4"))),
        (1, sorted((stim_dir / "headbanging").glob("*.mp4"))),
        (1, sorted((stim_dir / "rocking").glob("*.mp4"))),
        (0, sorted((av_dir / "background").glob("*.mp4"))),
    ]

    feats: list[list[float]] = []
    raw_risks: list[float] = []
    labels: list[int] = []
    groups: list[str] = []

    print("[OOF] Extracting Station 1B stimming features across cached video clips...")
    for y_val, paths in stim_sources:
        for path in paths:
            pose_frames, total_frames, dur_s = extract_pose_frames_from_video(
                path,
                cfg.models.pose_landmarker_path,
                target_fps=15,
                station_label="STIMMING",
            )
            res = score_pose_sequence(
                pose_frames,
                total_frames,
                dur_s,
                cfg.tasks["stimming"],
                calibrator_path="",
            )
            if res.completed and res.risk_score is not None:
                m = res.metrics
                raw_risks.append(float(res.risk_score) / 100.0)
                feats.append(
                    [
                        float(m.get("window_hit_ratio", 0.0)),
                        float(m.get("max_spectral_acf_product", 0.0)),
                        float(m.get("p80_spectral_acf_product", 0.0)),
                        float(m.get("max_peak_concentration", 0.0)),
                        float(m.get("max_autocorr", 0.0)),
                        float(m.get("median_detrended_ptp", 0.0)),
                    ]
                )
                labels.append(y_val)
                groups.append(path.stem.rsplit("_", 2)[0])

    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, class_weight="balanced", random_state=42))])
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_probs = cross_val_predict(pipe, X, y, groups=g, cv=sgkf, method="predict_proba")[:, 1]

    return {
        "stimming_raw_physics": {
            "station": "Station 1B: Stimming",
            "label": "AV-ASD + SSBD+ + StimASD (Raw Physics)",
            "is_prob": False,
            "y_true": y.tolist(),
            "y_score": raw_risks,
        },
        "stimming_calibrated_oof": {
            "station": "Station 1B: Stimming",
            "label": "AV-ASD + SSBD+ + StimASD (GroupKFold Cal)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": oof_probs.tolist(),
        },
    }


def _collect_dryad_oof(datasets_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute exact 5-fold OOF and cross-sensor predictions across the 98 original Dryad children."""
    cfg = load_config()
    bal_cfg = cfg.tasks["balance"]
    dryad_root = datasets_dir / "dryad_kinect" / "Dataset"
    asd_dir = dryad_root / "Autism" / "children with ASD"
    td_dir = dryad_root / "Typical"

    kin_feats, rgb_feats, raw_scores, labels = [], [], [], []
    print("[OOF] Extracting Station 3 Dryad arm-guard features (50 ASD + 50 TD original children)...")
    for y_lbl, base in ((1, asd_dir), (0, td_dir)):
        for sub in sorted(p for p in base.iterdir() if p.is_dir()):
            vdir = sub / "video"
            if not vdir.is_dir():
                continue
            xlsx = vdir / "8.xlsx"
            if not xlsx.is_file():
                cands = [x for x in vdir.glob("*.xlsx") if "_2d" not in x.name and "feature" not in x.name]
                if not cands:
                    continue
                xlsx = cands[0]
            vid = vdir / "video.avi"
            if not vid.is_file():
                continue

            k_frames, k_tot, k_dur = pose_frames_from_kinect_v2_xlsx(xlsx)
            k_res = score_balance_sequence(k_frames, k_tot, k_dur, bal_cfg, calibrator_path="")
            k_arm = extract_balance_arm_posture_features(k_frames)
            r_frames, _, _ = extract_pose_frames_from_video(
                vid,
                cfg.models.pose_landmarker_path,
                frame_stride=3,
                min_visibility=0.3,
            )
            r_arm = extract_balance_arm_posture_features(r_frames)
            if not k_res.completed or k_res.risk_score is None or k_arm is None or r_arm is None:
                continue
            kin_feats.append([k_arm[k] for k in BALANCE_CAL_FEATURE_NAMES])
            rgb_feats.append([r_arm[k] for k in BALANCE_CAL_FEATURE_NAMES])
            raw_scores.append(float(k_res.risk_score) / 100.0)
            labels.append(y_lbl)

    X_kin = np.asarray(kin_feats, dtype=np.float64)
    X_rgb = np.asarray(rgb_feats, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_rgb = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))])
    pipe_kin = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))])
    oof_rgb = cross_val_predict(pipe_rgb, X_rgb, y, cv=cv, method="predict_proba")[:, 1]
    oof_kin = cross_val_predict(pipe_kin, X_kin, y, cv=cv, method="predict_proba")[:, 1]

    x_k2r = np.zeros(len(y), dtype=np.float64)
    x_r2k = np.zeros(len(y), dtype=np.float64)
    for tr, te in cv.split(X_rgb, y):
        pipe_kin.fit(X_kin[tr], y[tr])
        x_k2r[te] = pipe_kin.predict_proba(X_rgb[te])[:, 1]
        pipe_rgb.fit(X_rgb[tr], y[tr])
        x_r2k[te] = pipe_rgb.predict_proba(X_kin[te])[:, 1]

    return {
        "balance_dryad_raw_physics": {
            "station": "Station 3: Balance & Gait",
            "label": "Dryad Gait (Raw Flat-Floor Physics)",
            "is_prob": False,
            "y_true": y.tolist(),
            "y_score": raw_scores,
        },
        "balance_dryad_rgb_mediapipe": {
            "station": "Station 3: Balance & Gait",
            "label": "Dryad Gait (RGB MediaPipe Deployed)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": oof_rgb.tolist(),
        },
        "balance_dryad_kinect_v2": {
            "station": "Station 3: Balance & Gait",
            "label": "Dryad Gait (Kinect v2 3D Upper Bound)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": oof_kin.tolist(),
        },
        "balance_dryad_kinect_to_rgb": {
            "station": "Station 3: Balance & Gait",
            "label": "Dryad Cross-Sensor (Kinect -> RGB)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": x_k2r.tolist(),
        },
        "balance_dryad_rgb_to_kinect": {
            "station": "Station 3: Balance & Gait",
            "label": "Dryad Cross-Sensor (RGB -> Kinect)",
            "is_prob": True,
            "y_true": y.tolist(),
            "y_score": x_r2k.tolist(),
        },
    }


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Stratified bootstrap 95% confidence interval for ROC-AUC."""
    auc_pt = float(roc_auc_score(y_true, y_score))
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([s_pos, s_neg])
        boot_aucs[b] = roc_auc_score(y_true[idx], y_score[idx])
    lo, hi = np.percentile(boot_aucs, [2.5, 97.5])
    return auc_pt, float(lo), float(hi)


def _confusion_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (y_score >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = (2.0 * prec * sens) / max(prec + sens, 1e-12)
    bacc = 0.5 * (sens + spec)
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bacc, 4),
    }


def compute_metrics_table(oof_data: dict[str, dict[str, Any]], n_boot: int = 2000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, entry in oof_data.items():
        y_true = np.asarray(entry["y_true"], dtype=np.int64)
        y_score = np.asarray(entry["y_score"], dtype=np.float64)
        auc_pt, ci_lo, ci_hi = _bootstrap_auc_ci(y_true, y_score, n_boot=n_boot, seed=42)
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        youden_idx = int(np.argmax(tpr - fpr))
        youden_thr = float(thresholds[youden_idx])
        cm_youden = _confusion_metrics(y_true, y_score, youden_thr)
        cm_05 = _confusion_metrics(y_true, y_score, 0.50)

        rows.append(
            {
                "track_id": key,
                "station": entry["station"],
                "model_label": entry["label"],
                "n_total": int(len(y_true)),
                "n_pos": int(np.sum(y_true == 1)),
                "n_neg": int(np.sum(y_true == 0)),
                "roc_auc": round(auc_pt, 4),
                "ci95_low": round(ci_lo, 4),
                "ci95_high": round(ci_hi, 4),
                "youden_j": round(float(tpr[youden_idx] - fpr[youden_idx]), 4),
                "youden": cm_youden,
                "at_050": cm_05,
            }
        )
    return rows


def plot_roc_4stations(
    oof_data: dict[str, dict[str, Any]],
    metrics_by_id: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Export 2x2 IEEE-style ROC figure covering all 4 calibrated screening stations."""
    serif = _resolve_serif_font()
    plt.rcParams["font.family"] = serif
    plt.rcParams["axes.edgecolor"] = "#222222"
    plt.rcParams["axes.linewidth"] = 0.8

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), facecolor="white")
    panels = [
        (
            axes[0, 0],
            "(a) Station 1A: Eye Gaze Tracking",
            [
                ("gaze_figshare_1d", "Figshare 1D (Deployed)", PRIMARY_SLATE, "-", 2.1, True),
                ("gaze_figshare_multi", "Figshare 3-Feature", TERTIARY_SLATE, "-.", 1.5, False),
                ("gaze_nih_15hz", "NIH Movie (15 Hz)", SECONDARY_GRAY, "--", 1.5, False),
            ],
        ),
        (
            axes[0, 1],
            "(b) Station 1B: Repetitive Motion (Stimming)",
            [
                ("stimming_calibrated_oof", "GroupKFold Calibrated", PRIMARY_SLATE, "-", 2.1, True),
                ("stimming_raw_physics", "Uncalibrated Physics", SECONDARY_GRAY, "--", 1.5, False),
            ],
        ),
        (
            axes[1, 0],
            "(c) Station 2: Auditory Response Latency",
            [
                ("audio_avsrt_3d", "AVSRT 3-Chime (RT+IQR+Miss)", PRIMARY_SLATE, "-", 2.1, True),
                ("audio_avsrt_1d", "AVSRT 1-Chime (1D RT)", SECONDARY_GRAY, "--", 1.5, False),
            ],
        ),
        (
            axes[1, 1],
            "(d) Station 3: Postural Balance & Gait",
            [
                ("balance_dryad_rgb_mediapipe", "Dryad RGB MediaPipe (Deployed)", PRIMARY_SLATE, "-", 2.1, True),
                ("balance_dryad_kinect_v2", "Dryad Kinect v2 (3D Ref)", TERTIARY_SLATE, "-.", 1.5, False),
                ("balance_dryad_raw_physics", "Raw Flat-Floor Physics", SECONDARY_GRAY, "--", 1.5, False),
            ],
        ),
    ]

    for ax, title, curves in panels:
        ax.set_facecolor("white")
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#AAAAAA", linestyle=":", linewidth=1.0, label="Chance (AUC = 0.500)")
        for tid, short_lbl, color, ls, lw, mark_youden in curves:
            d = oof_data[tid]
            m = metrics_by_id[tid]
            y_t = np.asarray(d["y_true"], dtype=np.int64)
            y_s = np.asarray(d["y_score"], dtype=np.float64)
            fpr, tpr, _ = roc_curve(y_t, y_s)
            lbl = f"{short_lbl}: {m['roc_auc']:.3f} [{m['ci95_low']:.3f}, {m['ci95_high']:.3f}]"
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=lbl)
            if mark_youden:
                yi = int(np.argmax(tpr - fpr))
                ax.scatter(
                    [fpr[yi]],
                    [tpr[yi]],
                    color=color,
                    edgecolors="white",
                    linewidths=0.9,
                    s=46,
                    zorder=6,
                )

        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8, loc="left")
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=9.3)
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9.3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.03)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, color=LIGHT_GRID, linewidth=0.5, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.8)
        ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.95,
            fontsize=7.6,
        )

    fig.suptitle(
        "Out-of-Fold ROC Curves with 95% Stratified Bootstrap Confidence Intervals (n = 2,000)",
        fontsize=12.2,
        fontweight="bold",
        y=0.982,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_calibration_auc_ci(metrics_by_id: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Export horizontal dot-whisker plot comparing ROC-AUC and 95% bootstrap CIs."""
    serif = _resolve_serif_font()
    plt.rcParams["font.family"] = serif
    plt.rcParams["axes.edgecolor"] = "#222222"
    plt.rcParams["axes.linewidth"] = 0.8

    ordered = [
        ("gaze_figshare_1d", "1A. Gaze: Figshare 1D (Deployed, n=57)", True),
        ("gaze_nih_15hz", "1A. Gaze: NIH Movie 15 Hz (n=99)", False),
        ("stimming_calibrated_oof", "1B. Stimming: GroupKFold Cal (Deployed, n=86)", True),
        ("stimming_raw_physics", "1B. Stimming: Raw Physics Baseline (n=86)", False),
        ("audio_avsrt_3d", "2. Audio: AVSRT 3-Chime 3D (Deployed, n=409)", True),
        ("audio_avsrt_1d", "2. Audio: AVSRT 1-Chime 1D Legacy (n=409)", False),
        ("balance_dryad_rgb_mediapipe", "3. Balance: Dryad RGB MediaPipe (Deployed, n=98)", True),
        ("balance_dryad_kinect_v2", "3. Balance: Dryad Kinect v2 3D Ref (n=98)", False),
        ("balance_dryad_kinect_to_rgb", "3. Balance: Cross-Sensor Kinect->RGB (n=98)", False),
        ("balance_dryad_raw_physics", "3. Balance: Raw Flat-Floor Physics (n=98)", False),
    ]

    fig, ax = plt.subplots(figsize=(9.8, 5.4), facecolor="white")
    ax.set_facecolor("white")
    y_pos = np.arange(len(ordered))[::-1]

    for yi, (tid, label, is_deployed) in zip(y_pos, ordered, strict=True):
        m = metrics_by_id[tid]
        auc = m["roc_auc"]
        lo = m["ci95_low"]
        hi = m["ci95_high"]
        color = PRIMARY_SLATE if is_deployed else SECONDARY_GRAY
        marker = "s" if is_deployed else "o"
        ax.errorbar(
            auc,
            yi,
            xerr=[[auc - lo], [hi - auc]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.7 if is_deployed else 1.2,
            capsize=3.5,
            markersize=6.5 if is_deployed else 5.2,
            zorder=5,
        )
        ax.text(
            hi + 0.012,
            yi,
            f"{auc:.3f} [{lo:.3f}, {hi:.3f}]",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if is_deployed else "normal",
            color=color,
        )

    ax.axvline(0.50, color="#888888", linestyle="--", linewidth=1.0, label="Chance (AUC = 0.50)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in ordered], fontsize=8.8)
    ax.set_xlim(0.36, 1.07)
    ax.set_xticks([0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax.set_xlabel("Out-of-Fold ROC-AUC with 95% Stratified Bootstrap Confidence Interval", fontsize=9.6)
    ax.set_title(
        "Empirical Discrimination Across All Four SenseGuard Stations (Deployed vs. Baselines)",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax.grid(True, axis="x", color=LIGHT_GRID, linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Custom clean legend
    from matplotlib.lines import Line2D  # noqa: E402

    handles = [
        Line2D([0], [0], color=PRIMARY_SLATE, marker="s", lw=1.7, markersize=6, label="Deployed Live Calibrator"),
        Line2D([0], [0], color=SECONDARY_GRAY, marker="o", lw=1.2, markersize=5, label="Baseline / Cross-Sensor Reference"),
        Line2D([0], [0], color="#888888", linestyle="--", lw=1.0, label="Chance Level (0.50)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-grade ROC curves, 95% CIs, and confusion tables.")
    parser.add_argument("--datasets-dir", type=Path, default=ROOT / "data" / "datasets")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--from-cache", action="store_true", help="Load cached OOF arrays instead of re-extracting video features.")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cache_path = args.datasets_dir / "oof_predictions.json"
    if args.from_cache and cache_path.is_file():
        oof_data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        oof_data = {}
        oof_data.update(_collect_gaze_oof(args.datasets_dir))
        oof_data.update(_collect_stimming_oof(args.datasets_dir))
        oof_data.update(_collect_audio_oof(args.datasets_dir))
        oof_data.update(_collect_dryad_oof(args.datasets_dir))
        cache_path.write_text(json.dumps(oof_data, indent=2), encoding="utf-8")
        print(f"[SAVED] {cache_path}")

    table = compute_metrics_table(oof_data, n_boot=args.n_boot)
    metrics_json = args.datasets_dir / "paper_metrics_table.json"
    metrics_csv = args.datasets_dir / "paper_metrics_table.csv"
    metrics_json.write_text(json.dumps(table, indent=2), encoding="utf-8")

    csv_fields = [
        "track_id",
        "station",
        "model_label",
        "n_total",
        "n_pos",
        "n_neg",
        "roc_auc",
        "ci95_low",
        "ci95_high",
        "youden_threshold",
        "youden_tp",
        "youden_fp",
        "youden_tn",
        "youden_fn",
        "youden_sensitivity",
        "youden_specificity",
        "youden_precision",
        "youden_f1",
        "thr050_sensitivity",
        "thr050_specificity",
        "thr050_precision",
        "thr050_f1",
    ]
    with metrics_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in table:
            yj = row["youden"]
            t5 = row["at_050"]
            writer.writerow(
                {
                    "track_id": row["track_id"],
                    "station": row["station"],
                    "model_label": row["model_label"],
                    "n_total": row["n_total"],
                    "n_pos": row["n_pos"],
                    "n_neg": row["n_neg"],
                    "roc_auc": row["roc_auc"],
                    "ci95_low": row["ci95_low"],
                    "ci95_high": row["ci95_high"],
                    "youden_threshold": yj["threshold"],
                    "youden_tp": yj["tp"],
                    "youden_fp": yj["fp"],
                    "youden_tn": yj["tn"],
                    "youden_fn": yj["fn"],
                    "youden_sensitivity": yj["sensitivity"],
                    "youden_specificity": yj["specificity"],
                    "youden_precision": yj["precision"],
                    "youden_f1": yj["f1"],
                    "thr050_sensitivity": t5["sensitivity"],
                    "thr050_specificity": t5["specificity"],
                    "thr050_precision": t5["precision"],
                    "thr050_f1": t5["f1"],
                }
            )

    by_id = {row["track_id"]: row for row in table}
    fig_roc = args.figures_dir / "fig_roc_curves_4stations.png"
    fig_ci = args.figures_dir / "fig_calibration_auc_ci.png"
    plot_roc_4stations(oof_data, by_id, fig_roc)
    plot_calibration_auc_ci(by_id, fig_ci)

    print(f"\n[SAVED] {metrics_json}")
    print(f"[SAVED] {metrics_csv}")
    print(f"[SAVED] {fig_roc}")
    print(f"[SAVED] {fig_ci}\n")
    for r in table:
        yj = r["youden"]
        print(
            f"{r['track_id']:28s} | n={r['n_total']:3d} | AUC={r['roc_auc']:.4f} "
            f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | "
            f"Sens={yj['sensitivity']:.3f} Spec={yj['specificity']:.3f} F1={yj['f1']:.3f}"
        )


if __name__ == "__main__":
    main()
