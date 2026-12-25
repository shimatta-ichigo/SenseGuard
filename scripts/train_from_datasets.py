"""Download open-access ASD datasets, train/calibrate models, and save benchmarks."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import joblib
import librosa
import numpy as np
import soundfile as sf
from scipy.io import loadmat
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import (
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from senseguard.config import load_config, project_root
from senseguard.modules.audio import analyze_audio_file, analyze_audio_signal
from senseguard.modules.balance import (
    BALANCE_CAL_FEATURE_NAMES,
    analyze_balance_video,
    extract_balance_arm_posture_features,
    score_balance_sequence,
)
from senseguard.modules.calibrator_io import export_calibrator_json
from senseguard.modules.gaze import analyze_gaze_video
from senseguard.modules.pose_utils import (
    extract_pose_frames_from_video,
    pose_frames_from_dream_session,
    pose_frames_from_kinect_v2_xlsx,
)
from senseguard.modules.stimming import analyze_stimming_video, score_pose_sequence

AVSRT_ZIP_URL = "https://ndownloader.figshare.com/files/35005687"
AVSRT_INFO_URL = "https://ndownloader.figshare.com/files/35005735"

EYE_FIGSHARE_ZIP_URL = "https://ndownloader.figshare.com/files/35980367"
NIH_TD_EYETRACK_URL = "https://ndownloader.figshare.com/files/18788429"
NIH_ASD_EYETRACK_URL = "https://ndownloader.figshare.com/files/18788432"
ZENODO_CHILD_SPEECH_URL = "https://zenodo.org/api/records/200495/files/english_children.zip/content"
STIMASD_XLSX_URL = "https://raw.githubusercontent.com/iris-zhaoyx/StimASD/main/StimASD.xlsx"

DREAM_SND_ZIP_URL = "https://api.researchdata.se/dataset/snd1156-1/1/file/data/DREAM2020_SND1156-001-V1.0.zip"
DREAM_SND_SIZE = 3261899695
DREAM_SND_SHA256 = "c02b74d46a9459cded8da060a1d62f7f057e27bc4c858497dfba2143e6d82530"

ASDSPEECH_BASE = "https://raw.githubusercontent.com/Dinstein-Lab/ASDSpeech/main/data"
AV_ASD_CSV_URL = "https://raw.githubusercontent.com/ShijianDeng/AV-ASD/main/dataset/csvs/dataset.csv"
SSBD_PLUS_CSV_URL = (
    "https://raw.githubusercontent.com/sarl-iiitb/ssbdplus-dataset/master/parser/ssbdplus_dataset.csv"
)


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size} bytes)")
        return dest
    print(f"[DOWN] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "SenseGuard-Dataset/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    print(f"[OK]   {dest.name} ({dest.stat().st_size} bytes)")
    return dest


def _col_index_from_ref(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def read_xlsx_rows(xlsx_path: Path) -> list[dict[str, str]]:
    """Parse the first worksheet of an XLSX file without external dependencies."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            strings = ["".join(si.itertext()) for si in root.findall("s:si", ns)]

        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        parsed_rows: list[list[str]] = []
        for row in sheet.findall(".//s:sheetData/s:row", ns):
            row_map: dict[int, str] = {}
            max_col = -1
            for cell in row.findall("s:c", ns):
                col_idx = _col_index_from_ref(cell.attrib.get("r", "A1"))
                max_col = max(max_col, col_idx)
                v = cell.find("s:v", ns)
                txt = v.text if v is not None and v.text is not None else ""
                if cell.attrib.get("t") == "s" and txt != "":
                    txt = strings[int(txt)]
                row_map[col_idx] = txt
            if max_col >= 0:
                parsed_rows.append([row_map.get(i, "") for i in range(max_col + 1)])

    if not parsed_rows:
        return []
    headers = [h.strip() for h in parsed_rows[0]]
    records: list[dict[str, str]] = []
    for row in parsed_rows[1:]:
        if not any(v.strip() for v in row):
            continue
        padded = row + [""] * max(0, len(headers) - len(row))
        records.append({headers[i]: padded[i].strip() for i in range(len(headers)) if headers[i]})
    return records


def train_avsrt_audio_calibrator(datasets_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Train empirical ASD vs. NT auditory reaction-time calibrator on AVSRT-Autism."""
    avsrt_dir = datasets_dir / "avsrt_autism"
    zip_path = download_file(AVSRT_ZIP_URL, avsrt_dir / "AVSRT_Autism_data.zip")
    info_path = download_file(AVSRT_INFO_URL, avsrt_dir / "AVSRT_Autism_subject_info.xlsx")

    subjects = read_xlsx_rows(info_path)
    X_rows: list[list[float]] = []
    y_labels: list[int] = []
    ages: list[float] = []
    nt_rts: list[float] = []
    asd_rts: list[float] = []
    child_nt_rts: list[float] = []
    child_asd_rts: list[float] = []

    with zipfile.ZipFile(zip_path) as zf:
        names_in_zip = set(zf.namelist())
        for subj in subjects:
            sid = subj.get("Subject", "")
            grp = subj.get("Group", "")
            if not sid or grp not in ("1", "2"):
                continue
            mat_name = f"data/sub_{sid}.mat"
            if mat_name not in names_in_zip:
                continue

            mat = loadmat(zf.open(mat_name))
            rts = mat["RTs"].ravel().astype(np.float64)
            conds = mat["conds"].ravel()

            # Verified condition mapping: 3=Audio-Visual, 4=Auditory, 5=Visual
            aud_all = rts[conds == 4]
            aud_valid = aud_all[np.isfinite(aud_all) & (aud_all > 50.0) & (aud_all < 3000.0)]
            if len(aud_valid) < 10:
                continue

            med_rt = float(np.median(aud_valid))
            iqr_rt = float(np.percentile(aud_valid, 75) - np.percentile(aud_valid, 25))
            miss_rate = float(1.0 - len(aud_valid) / max(len(aud_all), 1))
            age_val = float(subj.get("Age") or 0.0)
            is_asd = 1 if grp == "2" else 0

            X_rows.append([med_rt, iqr_rt, miss_rate])
            y_labels.append(is_asd)
            ages.append(age_val)
            if is_asd:
                asd_rts.append(med_rt)
                if 0.0 < age_val <= 12.0:
                    child_asd_rts.append(med_rt)
            else:
                nt_rts.append(med_rt)
                if 0.0 < age_val <= 12.0:
                    child_nt_rts.append(med_rt)

    X_raw = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_labels, dtype=np.int64)
    nt_median_ms = float(np.median(nt_rts))
    asd_median_ms = float(np.median(asd_rts))

    # Dimensionless delay ratio (subject RT / NT median RT) + IQR ratio + miss rate
    X_ratio = np.column_stack(
        [
            X_raw[:, 0] / max(nt_median_ms, 1.0),
            X_raw[:, 1] / max(nt_median_ms, 1.0),
            X_raw[:, 2],
        ]
    )

    # 1D delay-ratio model (used at live vocal inference when only spoken RT is measured)
    X_1d = X_ratio[:, :1]
    pipe_1d = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs_cv = cross_val_predict(pipe_1d, X_1d, y, cv=cv, method="predict_proba")[:, 1]
    preds_cv = (probs_cv >= 0.5).astype(int)
    roc_auc_1d = float(roc_auc_score(y, probs_cv))
    acc_1d = float(accuracy_score(y, preds_cv))

    # Multi-feature model benchmark (RT + variability + miss rate)
    pipe_full = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )
    probs_full_cv = cross_val_predict(pipe_full, X_ratio, y, cv=cv, method="predict_proba")[:, 1]
    roc_auc_full = float(roc_auc_score(y, probs_full_cv))

    pipe_1d.fit(X_1d, y)
    pipe_full.fit(X_ratio, y)
    p_at_nt_baseline = float(pipe_1d.predict_proba([[1.0]])[0, 1])
    nt_iqr_ratio_median = float(np.median(X_ratio[y == 0, 1]))
    p_at_nt_baseline_3d = float(pipe_full.predict_proba([[1.0, nt_iqr_ratio_median, 0.0]])[0, 1])

    models_dir.mkdir(parents=True, exist_ok=True)
    calibrator_path = models_dir / "audio_rt_calibrator.joblib"
    audio_payload = {
        "dataset": "AVSRT-Autism (Figshare 10.6084/m9.figshare.19706680)",
        "model_1d": pipe_1d,
        "model_3d": pipe_full,
        "feature_names_3d": ["median_delay_ratio", "iqr_delay_ratio", "miss_rate"],
        "nt_median_ms": nt_median_ms,
        "asd_median_ms": asd_median_ms,
        "nt_iqr_ratio_median": nt_iqr_ratio_median,
        "p_at_nt_baseline": p_at_nt_baseline,
        "p_at_nt_baseline_3d": p_at_nt_baseline_3d,
        "roc_auc_cv": roc_auc_1d,
        "roc_auc_full_cv": roc_auc_full,
        "n_subjects": int(len(y)),
    }
    joblib.dump(audio_payload, calibrator_path)
    export_calibrator_json(
        audio_payload,
        model_key="model_1d",
        extra_model_keys=("model_3d",),
        json_path=models_dir / "audio_rt_calibrator.json",
    )

    return {
        "dataset": "AVSRT-Autism (DOI: 10.6084/m9.figshare.19706680)",
        "n_total": int(len(y)),
        "n_nt": int(np.sum(y == 0)),
        "n_asd": int(np.sum(y == 1)),
        "nt_median_auditory_rt_ms": round(nt_median_ms, 2),
        "asd_median_auditory_rt_ms": round(asd_median_ms, 2),
        "nt_iqr_ratio_median": round(nt_iqr_ratio_median, 4),
        "child_6_12_nt_median_rt_ms": round(float(np.median(child_nt_rts)), 2) if child_nt_rts else None,
        "child_6_12_asd_median_rt_ms": round(float(np.median(child_asd_rts)), 2) if child_asd_rts else None,
        "cv_roc_auc_rt_ratio": round(roc_auc_1d, 4),
        "cv_accuracy_rt_ratio": round(acc_1d, 4),
        "cv_roc_auc_rt_iqr_miss": round(roc_auc_full, 4),
        "calibrator_path": str(models_dir / "audio_rt_calibrator.json"),
        "note": (
            "AVSRT measures button-press RT to pure auditory cues; SenseGuard maps live 3-chime "
            "spoken [median_delay_ratio, iqr_delay_ratio, miss_rate] onto model_3d (AUC 0.6638) "
            "and keeps model_1d (AUC 0.5869) for single-cue WAV replay."
        ),
    }


SHARED_ASDSPEECH_COLS: tuple[tuple[int, str], ...] = (
    (0, "mean_Pitch"),
    (1, "Pitch_var"),
    (2, "NormedPitch_var"),
    (3, "mean_MinPitch"),
    (5, "mean_MaxPitch"),
    (40, "mean_ZCR"),
    (41, "ZCR_var"),
    (46, "mean_LengthInRange"),
)


def train_asdspeech_severity_model(datasets_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Train/validate ADOS severity regression on Proposal Ref [2] (Dinstein-Lab/ASDSpeech)."""
    asd_dir = datasets_dir / "asdspeech"
    train_mat_path = download_file(f"{ASDSPEECH_BASE}/train_data.mat", asd_dir / "train_data.mat")
    download_file(f"{ASDSPEECH_BASE}/data_train.xlsx", asd_dir / "data_train.xlsx")
    t1_xlsx = download_file(f"{ASDSPEECH_BASE}/data_T1.xlsx", asd_dir / "data_T1.xlsx")
    t2_xlsx = download_file(f"{ASDSPEECH_BASE}/data_T2.xlsx", asd_dir / "data_T2.xlsx")

    mat = loadmat(str(train_mat_path))
    num_mats = int(np.squeeze(mat["num_matrices"])) if "num_matrices" in mat else 10
    raw_feats = mat["features"]
    per_rec_mats = raw_feats[np.arange(0, raw_feats.shape[0], num_mats)]

    X_full_list: list[np.ndarray] = []
    X_shared_list: list[np.ndarray] = []
    shared_indices = [idx for idx, _ in SHARED_ASDSPEECH_COLS]

    for entry in per_rec_mats:
        arr = np.asarray(entry[0], dtype=np.float64)[:, :49]
        feat_vec = np.concatenate([np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)])
        X_full_list.append(np.nan_to_num(feat_vec, nan=0.0))

        shared_vec = np.nanmedian(arr[:, shared_indices], axis=0)
        X_shared_list.append(np.nan_to_num(shared_vec, nan=0.0))

    X_full = np.vstack(X_full_list)
    X_shared = np.vstack(X_shared_list)
    y_ados = np.squeeze(mat["ADOS"]).astype(np.float64)
    y_sa = np.squeeze(mat["sa"]).astype(np.float64)
    y_css = np.squeeze(mat["css"]).astype(np.float64)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pipe_ados = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=150.0))])
    preds_ados = cross_val_predict(pipe_ados, X_full, y_ados, cv=cv)
    mae_ados = float(mean_absolute_error(y_ados, preds_ados))
    r_ados = float(pearsonr(y_ados, preds_ados).statistic)

    pipe_sa = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=150.0))])
    preds_sa = cross_val_predict(pipe_sa, X_full, y_sa, cv=cv)
    mae_sa = float(mean_absolute_error(y_sa, preds_sa))
    r_sa = float(pearsonr(y_sa, preds_sa).statistic)

    pipe_shared = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=50.0))])
    preds_css = cross_val_predict(pipe_shared, X_shared, y_css, cv=cv)
    mae_css_shared = float(mean_absolute_error(y_css, preds_css))
    r_css_shared = float(pearsonr(y_css, preds_css).statistic)

    pipe_ados.fit(X_full, y_ados)
    pipe_sa.fit(X_full, y_sa)
    pipe_shared.fit(X_shared, y_css)

    # Strict held-out longitudinal test evaluation on unseen T1 (n=61) and T2 (n=61)
    test_mats_dir = asd_dir / "test_mats"
    test_mats_dir.mkdir(parents=True, exist_ok=True)
    holdout_metrics: dict[str, dict[str, float | int]] = {}
    for split_name, xlsx_file in (("T1", t1_xlsx), ("T2", t2_xlsx)):
        rows_tp = read_xlsx_rows(xlsx_file)
        X_tp_list: list[np.ndarray] = []
        ya_tp: list[float] = []
        ys_tp: list[float] = []
        for row in rows_tp:
            rid = row.get("rec_id", "").strip()
            if not rid:
                continue
            mat_p = download_file(f"{ASDSPEECH_BASE}/{rid}.mat", test_mats_dir / f"{rid}.mat")
            arr_tp = np.asarray(loadmat(str(mat_p))["features"][0][0], dtype=np.float64)[:, :49]
            fvec_tp = np.nan_to_num(
                np.concatenate([np.nanmean(arr_tp, axis=0), np.nanstd(arr_tp, axis=0)]),
                nan=0.0,
            )
            X_tp_list.append(fvec_tp)
            ya_tp.append(float(row["ADOS"]))
            ys_tp.append(float(row["SA"]))
        if X_tp_list:
            X_tp = np.vstack(X_tp_list)
            pa_tp = pipe_ados.predict(X_tp)
            ps_tp = pipe_sa.predict(X_tp)
            holdout_metrics[split_name] = {
                "n_recordings": len(ya_tp),
                "ados_pearson_r": round(float(pearsonr(ya_tp, pa_tp).statistic), 4),
                "ados_mae": round(float(mean_absolute_error(ya_tp, pa_tp)), 3),
                "sa_pearson_r": round(float(pearsonr(ys_tp, ps_tp).statistic), 4),
                "sa_mae": round(float(mean_absolute_error(ys_tp, ps_tp)), 3),
            }

    model_path = models_dir / "asdspeech_severity_model.joblib"
    joblib.dump(
        {
            "dataset": "Dinstein-Lab/ASDSpeech (Eni et al., Translational Psychiatry 2025)",
            "ados_regressor": pipe_ados,
            "sa_regressor": pipe_sa,
            "shared_css_regressor": pipe_shared,
            "shared_feature_names": [name for _, name in SHARED_ASDSPEECH_COLS],
            "n_recordings": int(len(y_ados)),
            "cv_mae_ados": mae_ados,
            "cv_r_ados": r_ados,
            "cv_mae_sa": mae_sa,
            "cv_r_sa": r_sa,
            "cv_mae_css_shared": mae_css_shared,
            "cv_r_css_shared": r_css_shared,
            "holdout_longitudinal": holdout_metrics,
        },
        model_path,
    )

    return {
        "dataset": "Dinstein-Lab/ASDSpeech (Proposal Ref [2])",
        "n_recordings": int(len(y_ados)),
        "feature_shape_per_rec": "100x49 -> 98 summary stats",
        "cv_5fold_ados_mae": round(mae_ados, 3),
        "cv_5fold_ados_pearson_r": round(r_ados, 4),
        "cv_5fold_sa_mae": round(mae_sa, 3),
        "cv_5fold_sa_pearson_r": round(r_sa, 4),
        "shared_8feat_css_mae": round(mae_css_shared, 3),
        "shared_8feat_css_pearson_r": round(r_css_shared, 4),
        "holdout_longitudinal": holdout_metrics,
        "shared_features": [name for _, name in SHARED_ASDSPEECH_COLS],
        "model_path": str(model_path),
        "note": "Severity regression within diagnosed ASD cohort + independent longitudinal T1/T2 validation.",
    }


def benchmark_zenodo_child_speech(datasets_dir: Path) -> dict[str, Any]:
    """Measure TD young-child pitch & ZCR reference norms on Zenodo 200495 at 16 kHz."""
    cfg = load_config()
    zip_path = download_file(
        ZENODO_CHILD_SPEECH_URL,
        datasets_dir / "zenodo_child_speech" / "english_children.zip",
    )
    iqrs: list[float] = []
    f0s: list[float] = []
    zcrs: list[float] = []
    risks: list[float] = []
    with zipfile.ZipFile(zip_path) as zf:
        wavs = sorted(
            n for n in zf.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n
        )
        step = max(1, len(wavs) // 80)
        for name in wavs[::step][:80]:
            data, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != 16000:
                data = librosa.resample(data, orig_sr=sr, target_sr=16000)
                sr = 16000
            res = analyze_audio_signal(data, sr, cfg.tasks["audio"])
            if res.completed and float(res.metrics.get("f0_iqr_hz", 0.0)) > 0.0:
                iqrs.append(float(res.metrics["f0_iqr_hz"]))
                f0s.append(float(res.metrics["f0_median_hz"]))
                zcrs.append(float(res.metrics["mean_zcr"]))
                if res.risk_score is not None:
                    risks.append(float(res.risk_score))

    return {
        "dataset": "Children Speech Recording (Zenodo 200495)",
        "total_wavs_in_archive": len(wavs),
        "n_voiced_evaluated_16khz": len(iqrs),
        "median_f0_hz": round(float(np.median(f0s)), 2) if f0s else None,
        "f0_iqr_p25_p50_p75_hz": [round(float(x), 2) for x in np.percentile(iqrs, [25, 50, 75])] if iqrs else [],
        "median_zcr": round(float(np.median(zcrs)), 4) if zcrs else None,
        "calibrated_expected_pitch_iqr_hz": float(cfg.tasks["audio"].get("expected_pitch_iqr_hz", 28.0)),
        "median_td_prosody_risk": round(float(np.median(risks)), 2) if risks else None,
        "low_risk_specificity_pct": round(100.0 * sum(1 for r in risks if r <= cfg.fusion.low_max) / max(len(risks), 1), 1),
    }


def train_eye_tracking_calibrator(datasets_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Train gaze fixation/attention calibrator on Figshare 20113592 + validate NIH 1000Hz->15Hz."""
    fig_dir = datasets_dir / "eyetracking_figshare"
    nih_dir = datasets_dir / "nih_eyetracking"
    fig_zip = download_file(EYE_FIGSHARE_ZIP_URL, fig_dir / "Eye-Tracking Dataset.zip")
    nih_td = download_file(NIH_TD_EYETRACK_URL, nih_dir / "RawEyetrackingTD.mat")
    nih_asd = download_file(NIH_ASD_EYETRACK_URL, nih_dir / "RawEyetrackingASD.mat")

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

    X_fig_1d: list[list[float]] = []
    X_fig_full: list[list[float]] = []
    y_fig: list[int] = []
    for pid, r in meta.items():
        if pid not in p_stats:
            continue
        st = p_stats[pid]
        fix_r = st["fix"] / max(st["n"], 1)
        tr_r = float(np.median(st["tr"])) / 100.0 if st["tr"] else fix_r
        disp = float(np.hypot(np.std(st["xs"]), np.std(st["ys"]))) if len(st["xs"]) > 10 else 300.0
        X_fig_1d.append([fix_r])
        X_fig_full.append([fix_r, tr_r, disp])
        y_fig.append(1 if r["Class"].strip() == "ASD" else 0)

    X1 = np.asarray(X_fig_1d, dtype=np.float64)
    Xf = np.asarray(X_fig_full, dtype=np.float64)
    yf = np.asarray(y_fig, dtype=np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_1d = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))])
    pipe_f = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))])
    auc_1d = float(roc_auc_score(yf, cross_val_predict(pipe_1d, X1, yf, cv=cv, method="predict_proba")[:, 1]))
    auc_full = float(roc_auc_score(yf, cross_val_predict(pipe_f, Xf, yf, cv=cv, method="predict_proba")[:, 1]))
    pipe_1d.fit(X1, yf)

    models_dir.mkdir(parents=True, exist_ok=True)
    gaze_cal_path = models_dir / "gaze_calibrator.joblib"
    gaze_payload = {
        "dataset": "Eye-Tracking ASD (Figshare 10.6084/m9.figshare.20113592)",
        "model_1d": pipe_1d,
        "n_subjects": int(len(yf)),
        "td_median_fix_ratio": float(np.median(X1[yf == 0])),
        "asd_median_fix_ratio": float(np.median(X1[yf == 1])),
        "cv_roc_auc_1d": auc_1d,
        "cv_roc_auc_full": auc_full,
    }
    joblib.dump(gaze_payload, gaze_cal_path)
    export_calibrator_json(gaze_payload, model_key="model_1d", json_path=models_dir / "gaze_calibrator.json")

    # NIH 1000 Hz -> 15 Hz movie viewing validation
    td_mat = loadmat(str(nih_td))["eyeMovements"][:, :, :, ::66]
    asd_mat = loadmat(str(nih_asd))["eyeMovementsASD"][:, :, :, ::66]

    def _nih_subj_feats(arr: np.ndarray) -> np.ndarray:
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

    X_nih = np.vstack([_nih_subj_feats(asd_mat), _nih_subj_feats(td_mat)])
    y_nih = np.asarray([1] * asd_mat.shape[0] + [0] * td_mat.shape[0], dtype=np.int64)
    p_nih = cross_val_predict(pipe_f, X_nih, y_nih, cv=cv, method="predict_proba")[:, 1]
    nih_auc = float(roc_auc_score(y_nih, p_nih))

    return {
        "figshare_20113592": {
            "dataset": "Eye-Tracking ASD (DOI: 10.6084/m9.figshare.20113592)",
            "n_matched": int(len(yf)),
            "n_asd": int(np.sum(yf == 1)),
            "n_td": int(np.sum(yf == 0)),
            "td_median_fix_ratio": round(float(np.median(X1[yf == 0])), 4),
            "asd_median_fix_ratio": round(float(np.median(X1[yf == 1])), 4),
            "cv_5fold_roc_auc_fix_ratio": round(auc_1d, 4),
            "cv_5fold_roc_auc_multi": round(auc_full, 4),
            "calibrator_path": str(gaze_cal_path),
        },
        "nih_movie_eyetracking_15hz": {
            "dataset": "NIH Figshare Movie Eye-Tracking (DOI: 10.35092/yhjc.c.4741556)",
            "n_total": int(len(y_nih)),
            "n_asd": int(asd_mat.shape[0]),
            "n_td": int(td_mat.shape[0]),
            "cv_5fold_roc_auc": round(nih_auc, 4),
        },
        "note": "Screen corneal-reflection gaze tracking calibrates fixation stability & off-screen risk boundaries.",
    }


def _yt_dlp_executable() -> str:
    sibling = Path(sys.executable).with_name("yt-dlp.exe" if sys.platform == "win32" else "yt-dlp")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("yt-dlp")
    if found:
        return found
    raise FileNotFoundError("yt-dlp executable not found inside virtual environment or PATH.")


def _download_youtube_clip(
    video_id_or_url: str,
    start_s: int,
    end_s: int,
    out_mp4: Path,
    ffmpeg_exe: str,
) -> bool:
    if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
        return True
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    yt_dlp = _yt_dlp_executable()

    if video_id_or_url.startswith("http"):
        urls = [video_id_or_url]
    else:
        urls = [
            f"https://www.youtube.com/watch?v={video_id_or_url}",
            f"https://www.youtube.com/shorts/{video_id_or_url}",
        ]

    for url in urls:
        cmd = [
            yt_dlp,
            "--no-warnings",
            "--quiet",
            "--ffmpeg-location",
            ffmpeg_exe,
            "--download-sections",
            f"*{start_s}-{end_s}",
            "--force-keyframes-at-cuts",
            "-f",
            "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480]/best",
            "--merge-output-format",
            "mp4",
            "-o",
            str(out_mp4),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            return True
        out_mp4.unlink(missing_ok=True)
    return False


def _extract_wav_from_mp4(mp4_path: Path, wav_path: Path, ffmpeg_exe: str) -> bool:
    if wav_path.is_file() and wav_path.stat().st_size > 1000:
        return True
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(mp4_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return res.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 1000


def _collect_av_asd_bucket(
    rows: list[dict[str, str]],
    *,
    label_col: str,
    require_non_background: bool,
    out_dir: Path,
    ffmpeg_exe: str,
    target_count: int = 5,
    extract_wav: bool = False,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any temporary test clips left over
    for stray in out_dir.parent.glob("_test*"):
        stray.unlink(missing_ok=True)

    existing = sorted(out_dir.glob("*.mp4"))
    if len(existing) >= target_count:
        collected = existing[:target_count]
        if extract_wav:
            for mp4 in collected:
                _extract_wav_from_mp4(mp4, mp4.with_suffix(".wav"), ffmpeg_exe)
        return collected

    collected: list[Path] = list(existing)
    seen_vids: set[str] = {p.stem.split("_")[0] for p in existing}

    for row in rows:
        if len(collected) >= target_count:
            break
        if row.get(label_col, "0").strip() != "1":
            continue
        if require_non_background and row.get("Background", "0").strip() == "1":
            continue
        parts = row["Video_ID"].rsplit("_", 2)
        if len(parts) != 3:
            continue
        vid_id, start_s, end_s = parts[0], int(parts[1]), int(parts[2])
        dur = end_s - start_s
        if not (5 <= dur <= 20) or vid_id in seen_vids:
            continue

        out_mp4 = out_dir / f"{vid_id}_{start_s}_{end_s}.mp4"
        if _download_youtube_clip(vid_id, start_s, end_s, out_mp4, ffmpeg_exe):
            print(f"[CLIP] AV-ASD ({label_col}) -> {out_mp4.name}")
            seen_vids.add(vid_id)
            collected.append(out_mp4)
            if extract_wav:
                _extract_wav_from_mp4(out_mp4, out_mp4.with_suffix(".wav"), ffmpeg_exe)
    return collected


def _collect_ssbd_plus_clips(
    csv_path: Path,
    out_dir: Path,
    ffmpeg_exe: str,
    target_count: int = 5,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.mp4"))
    if len(existing) >= target_count:
        return existing[:target_count]

    collected: list[Path] = list(existing)
    seen_urls: set[str] = set()
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if len(collected) >= target_count:
                break
            cat = row.get("action_category", "").strip().lower()
            if cat not in ("armflapping", "spinning"):
                continue
            url = row.get("youtube_video_url", "").strip()
            start_s = int(float(row.get("action_start_time", 0)))
            end_s = int(float(row.get("action_end_time", 0)))
            dur = end_s - start_s
            if not url or url in seen_urls or not (5 <= dur <= 20):
                continue
            xml_name = row.get("xml_file_name", "ssbd").strip()
            out_mp4 = out_dir / f"{xml_name}_{cat}_{start_s}_{end_s}.mp4"
            if _download_youtube_clip(url, start_s, end_s, out_mp4, ffmpeg_exe):
                print(f"[CLIP] SSBD+ ({cat}) -> {out_mp4.name}")
                seen_urls.add(url)
                collected.append(out_mp4)
    return collected


def _parse_stimasd_time(val: str) -> float | None:
    text = (val or "").strip()
    if not text:
        return None
    if ":" in text:
        parts = [float(x) for x in text.split(":")]
        if len(parts) == 4:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2] + parts[3] / 30.0
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
    num = float(text)
    return num * 86400.0 if num < 0.2 else num


def _collect_stimasd_bucket(
    rows: list[dict[str, str]],
    *,
    category_id: str,
    out_dir: Path,
    ffmpeg_exe: str,
    target_count: int = 15,
) -> list[Path]:
    """Collect single-person (persons==1) clips for a StimASD stereotypy category."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.mp4"))
    if len(existing) >= target_count:
        return existing

    collected: list[Path] = list(existing)
    seen_urls: set[str] = set()
    for row in rows:
        if len(collected) >= target_count:
            break
        if row.get("category", "").strip() != category_id:
            continue
        pnum = row.get("persons（num）", row.get("persons(num)", "")).strip()
        if pnum != "1":
            continue
        st = _parse_stimasd_time(row.get("start", ""))
        en = _parse_stimasd_time(row.get("end", ""))
        url = row.get("url", "").strip()
        if st is None or en is None or not url or url in seen_urls:
            continue
        s_i = max(0, int(st))
        e_i = max(s_i + 4, int(round(en)))
        if not (4 <= (e_i - s_i) <= 20):
            continue
        rid = row.get("id", "x").strip()
        out_mp4 = out_dir / f"stim_{rid}_c{category_id}_{s_i}_{e_i}.mp4"
        if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            if out_mp4 not in collected:
                collected.append(out_mp4)
            seen_urls.add(url)
            continue
        if _download_youtube_clip(url, s_i, e_i, out_mp4, ffmpeg_exe):
            print(f"[CLIP] StimASD c{category_id} -> {out_mp4.name}")
            seen_urls.add(url)
            collected.append(out_mp4)
    return collected


def benchmark_av_asd_and_ssbd(
    datasets_dir: Path,
    models_dir: Path,
    *,
    clips_per_class: int = 20,
) -> dict[str, Any]:
    """Benchmark AV-ASD + SSBD+ + StimASD clips and fit GroupKFold stimming calibrator."""
    cfg = load_config()
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    av_dir = datasets_dir / "av_asd_clips"
    ssbd_dir = datasets_dir / "ssbd_plus_clips"
    stim_dir = datasets_dir / "stimasd"
    av_csv = download_file(AV_ASD_CSV_URL, av_dir / "dataset.csv")
    ssbd_csv = download_file(SSBD_PLUS_CSV_URL, ssbd_dir / "ssbdplus_dataset.csv")
    stim_xlsx = download_file(STIMASD_XLSX_URL, stim_dir / "StimASD.xlsx")

    with av_csv.open("r", encoding="utf-8") as fh:
        av_rows = list(csv.DictReader(fh))
    stim_rows = read_xlsx_rows(stim_xlsx)

    av_stim_clips = _collect_av_asd_bucket(
        av_rows,
        label_col="Upper Limb Stereotypies",
        require_non_background=True,
        out_dir=av_dir / "stimming",
        ffmpeg_exe=ffmpeg_exe,
        target_count=clips_per_class,
    )
    eye_clips = _collect_av_asd_bucket(
        av_rows,
        label_col="Absence or Avoidance of Eye Contact",
        require_non_background=True,
        out_dir=av_dir / "eye_contact_avoidance",
        ffmpeg_exe=ffmpeg_exe,
        target_count=min(6, clips_per_class),
    )
    verbal_clips = _collect_av_asd_bucket(
        av_rows,
        label_col="Non-Responsiveness to Verbal Interaction",
        require_non_background=True,
        out_dir=av_dir / "verbal_non_responsive",
        ffmpeg_exe=ffmpeg_exe,
        target_count=min(6, clips_per_class),
        extract_wav=True,
    )
    bg_clips = _collect_av_asd_bucket(
        av_rows,
        label_col="Background",
        require_non_background=False,
        out_dir=av_dir / "background",
        ffmpeg_exe=ffmpeg_exe,
        target_count=clips_per_class,
        extract_wav=True,
    )
    ssbd_clips = _collect_ssbd_plus_clips(
        ssbd_csv, ssbd_dir / "armflapping", ffmpeg_exe, target_count=min(15, clips_per_class)
    )
    stim_arm_clips = _collect_stimasd_bucket(
        stim_rows, category_id="0", out_dir=stim_dir / "armflapping", ffmpeg_exe=ffmpeg_exe, target_count=15
    )
    stim_hb_clips = _collect_stimasd_bucket(
        stim_rows, category_id="2", out_dir=stim_dir / "headbanging", ffmpeg_exe=ffmpeg_exe, target_count=10
    )
    stim_rock_clips = _collect_stimasd_bucket(
        stim_rows, category_id="6", out_dir=stim_dir / "rocking", ffmpeg_exe=ffmpeg_exe, target_count=10
    )
    stim_toe_clips = _collect_stimasd_bucket(
        stim_rows, category_id="4", out_dir=stim_dir / "toewalking", ffmpeg_exe=ffmpeg_exe, target_count=15
    )

    # Ensure all on-disk clips in expanded folders are evaluated consistently
    av_stim_clips = sorted((av_dir / "stimming").glob("*.mp4"))
    ssbd_clips = sorted((ssbd_dir / "armflapping").glob("*.mp4"))
    stim_arm_clips = sorted((stim_dir / "armflapping").glob("*.mp4"))
    stim_hb_clips = sorted((stim_dir / "headbanging").glob("*.mp4"))
    stim_rock_clips = sorted((stim_dir / "rocking").glob("*.mp4"))
    stim_toe_clips = sorted((stim_dir / "toewalking").glob("*.mp4"))
    bg_clips = sorted((av_dir / "background").glob("*.mp4"))

    detail_rows: list[dict[str, Any]] = []

    # 1. Extract uncalibrated physics features across all 82+ stimming vs background clips
    stim_feats: list[list[float]] = []
    stim_labels: list[int] = []
    stim_groups: list[str] = []
    raw_physics_pos: list[float] = []
    raw_physics_neg: list[float] = []

    stim_sources = [
        (1, "av_asd_stimming", av_stim_clips),
        (1, "ssbd_plus_stimming", ssbd_clips),
        (1, "stimasd_armflapping", stim_arm_clips),
        (1, "stimasd_headbanging", stim_hb_clips),
        (1, "stimasd_rocking", stim_rock_clips),
        (0, "av_asd_background", bg_clips),
    ]
    for y_val, group_label, paths in stim_sources:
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
            m = res.metrics
            detail_rows.append(
                {
                    "group": group_label,
                    "task": "stimming",
                    "file": path.name,
                    "completed": res.completed,
                    "risk_score": res.risk_score,
                    "confidence": res.confidence,
                    "duration_s": res.duration_s,
                    "error": res.error_reason or "",
                }
            )
            if res.completed and res.risk_score is not None:
                if y_val == 1:
                    raw_physics_pos.append(float(res.risk_score))
                else:
                    raw_physics_neg.append(float(res.risk_score))
                stim_feats.append(
                    [
                        float(m.get("window_hit_ratio", 0.0)),
                        float(m.get("max_spectral_acf_product", 0.0)),
                        float(m.get("p80_spectral_acf_product", 0.0)),
                        float(m.get("max_peak_concentration", 0.0)),
                        float(m.get("max_autocorr", 0.0)),
                        float(m.get("median_detrended_ptp", 0.0)),
                    ]
                )
                stim_labels.append(y_val)
                stim_groups.append(path.stem.rsplit("_", 2)[0])

    # Strictly out-of-fold StratifiedGroupKFold CV for stimming calibrator
    X_st = np.asarray(stim_feats, dtype=np.float64)
    y_st = np.asarray(stim_labels, dtype=np.int64)
    g_st = np.asarray(stim_groups)
    pipe_st = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", random_state=42)),
        ]
    )
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_probs = cross_val_predict(pipe_st, X_st, y_st, groups=g_st, cv=sgkf, method="predict_proba")[:, 1]
    oof_cv_auc = round(float(roc_auc_score(y_st, oof_probs)), 4)

    pipe_st.fit(X_st, y_st)
    p_zero = float(pipe_st.predict_proba(np.zeros((1, X_st.shape[1]), dtype=np.float64))[0, 1])
    p_high = float(np.percentile(pipe_st.predict_proba(X_st[y_st == 1])[:, 1], 95))
    models_dir.mkdir(parents=True, exist_ok=True)
    stim_cal_path = models_dir / "stimming_calibrator.joblib"
    raw_phys_auc = round(
        float(roc_auc_score([1] * len(raw_physics_pos) + [0] * len(raw_physics_neg), raw_physics_pos + raw_physics_neg)),
        4,
    )
    stim_payload = {
        "dataset": "AV-ASD + SSBD+ + StimASD (persons==1)",
        "model": pipe_st,
        "feature_names": [
            "window_hit_ratio",
            "max_spectral_acf_product",
            "p80_spectral_acf_product",
            "max_peak_concentration",
            "max_autocorr",
            "median_detrended_ptp",
        ],
        "p_zero": p_zero,
        "p_high": max(p_high, p_zero + 0.15),
        "oof_cv_roc_auc": oof_cv_auc,
        "raw_physics_roc_auc": raw_phys_auc,
        "n_samples": int(len(y_st)),
        "n_pos": int(np.sum(y_st == 1)),
        "n_neg": int(np.sum(y_st == 0)),
    }
    joblib.dump(stim_payload, stim_cal_path)
    export_calibrator_json(stim_payload, model_key="model", json_path=models_dir / "stimming_calibrator.json")

    def _eval_group(paths: list[Path], task: str, group_label: str) -> list[float]:
        scores: list[float] = []
        for path in paths:
            if task == "gaze":
                res = analyze_gaze_video(path, cfg.models.face_landmarker_path, cfg.tasks["gaze"])
            elif task == "balance":
                res = analyze_balance_video(path, cfg.models.pose_landmarker_path, cfg.tasks["balance"])
            else:
                wav = path.with_suffix(".wav")
                if not wav.is_file():
                    continue
                res = analyze_audio_file(wav, cfg.tasks["audio"], target_sr=cfg.hardware.audio_sample_rate)

            detail_rows.append(
                {
                    "group": group_label,
                    "task": task,
                    "file": path.name,
                    "completed": res.completed,
                    "risk_score": res.risk_score,
                    "confidence": res.confidence,
                    "duration_s": res.duration_s,
                    "error": res.error_reason or "",
                }
            )
            if res.completed and res.risk_score is not None:
                scores.append(float(res.risk_score))
        return scores

    gaze_pos_scores = _eval_group(eye_clips, "gaze", "eye_avoidance_pos")
    gaze_neg_scores = _eval_group(bg_clips[:6], "gaze", "background_neg")
    aud_pos_scores = _eval_group(verbal_clips, "audio", "verbal_non_resp_pos")
    aud_neg_scores = _eval_group(bg_clips[:6], "audio", "background_neg")
    bal_pos_scores = _eval_group(stim_toe_clips, "balance", "stimasd_toewalking_pos")
    bal_neg_scores = _eval_group(bg_clips, "balance", "background_neg")

    details_csv = datasets_dir / "video_eval_details.csv"
    if detail_rows:
        with details_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(detail_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detail_rows)

    def _auc(pos: list[float], neg: list[float]) -> float | None:
        if len(pos) < 2 or len(neg) < 2:
            return None
        y_true = [1] * len(pos) + [0] * len(neg)
        y_score = pos + neg
        return round(float(roc_auc_score(y_true, y_score)), 4)

    return {
        "dataset": "AV-ASD + SSBD+ + StimASD (single-person filtered)",
        "clips_evaluated": {
            "av_asd_stimming": len(av_stim_clips),
            "ssbd_plus_stimming": len(ssbd_clips),
            "stimasd_armflapping": len(stim_arm_clips),
            "stimasd_headbanging": len(stim_hb_clips),
            "stimasd_rocking": len(stim_rock_clips),
            "stimasd_toewalking": len(stim_toe_clips),
            "av_asd_eye_avoidance": len(eye_clips),
            "av_asd_verbal_non_responsive": len(verbal_clips),
            "av_asd_background": len(bg_clips),
        },
        "stimming_benchmark": {
            "pos_completed": len(raw_physics_pos),
            "neg_completed": len(raw_physics_neg),
            "raw_pos_mean_risk": round(float(np.mean(raw_physics_pos)), 2) if raw_physics_pos else None,
            "raw_neg_mean_risk": round(float(np.mean(raw_physics_neg)), 2) if raw_physics_neg else None,
            "raw_physics_roc_auc": raw_phys_auc,
            "calibrated_oof_group_cv_roc_auc": oof_cv_auc,
            "calibrator_path": str(stim_cal_path),
        },
        "gaze_youtube_caveat_benchmark": {
            "pos_completed": len(gaze_pos_scores),
            "neg_completed": len(gaze_neg_scores),
            "pos_mean_risk": round(float(np.mean(gaze_pos_scores)), 2) if gaze_pos_scores else None,
            "neg_mean_risk": round(float(np.mean(gaze_neg_scores)), 2) if gaze_neg_scores else None,
            "roc_auc": _auc(gaze_pos_scores, gaze_neg_scores),
            "note": "In-the-wild YouTube clips lack a fixed monitor target; see Figshare/NIH eye-tracking calibration.",
        },
        "audio_youtube_caveat_benchmark": {
            "pos_completed": len(aud_pos_scores),
            "neg_completed": len(aud_neg_scores),
            "pos_mean_risk": round(float(np.mean(aud_pos_scores)), 2) if aud_pos_scores else None,
            "neg_mean_risk": round(float(np.mean(aud_neg_scores)), 2) if aud_neg_scores else None,
            "roc_auc": _auc(aud_pos_scores, aud_neg_scores),
            "note": "Raw YouTube audio lacks cue onset t0 and contains background speech/music.",
        },
        "balance_toewalking_caveat_benchmark": {
            "pos_completed": len(bal_pos_scores),
            "neg_completed": len(bal_neg_scores),
            "pos_mean_risk": round(float(np.mean(bal_pos_scores)), 2) if bal_pos_scores else None,
            "neg_mean_risk": round(float(np.mean(bal_neg_scores)), 2) if bal_neg_scores else None,
            "roc_auc": _auc(bal_pos_scores, bal_neg_scores),
            "note": "Free-play YouTube clips are not controlled narrow-beam walking; see dryad_balance_gait (DOI: 10.5061/dryad.s7h44j150) for frontal gait calibration.",
        },
        "details_csv": str(details_csv),
    }


def _ensure_dream_dataset_zip(dream_dir: Path) -> Path:
    """Ensure extracted DREAMdataset.zip exists locally, downloading via Range chunks if needed."""
    dream_dir.mkdir(parents=True, exist_ok=True)
    inner_zip = dream_dir / "DREAMdataset.zip"
    if inner_zip.is_file() and inner_zip.stat().st_size > 1_000_000_000:
        print(f"[SKIP] {inner_zip.name} ({inner_zip.stat().st_size} bytes)")
        return inner_zip

    outer_zip = dream_dir / "DREAM2020_SND1156-001-V1.0.zip"
    if not outer_zip.is_file() or outer_zip.stat().st_size != DREAM_SND_SIZE:
        part = outer_zip.with_suffix(".zip.part")
        state_path = outer_zip.with_suffix(".zip.done.json")
        chunk_size = 4 * 1024 * 1024
        n_chunks = (DREAM_SND_SIZE + chunk_size - 1) // chunk_size
        done_set: set[int] = set(json.loads(state_path.read_text())) if state_path.exists() else set()
        if not part.exists() or part.stat().st_size != DREAM_SND_SIZE:
            done_set.clear()
            with part.open("wb") as fh:
                fh.truncate(DREAM_SND_SIZE)

        def _fetch_chunk(idx: int) -> tuple[int, int, bytes]:
            start = idx * chunk_size
            end = min(DREAM_SND_SIZE - 1, start + chunk_size - 1)
            expected_len = end - start + 1
            for attempt in range(8):
                try:
                    req = urllib.request.Request(
                        DREAM_SND_ZIP_URL,
                        headers={
                            "User-Agent": "SenseGuard-Dataset/1.0",
                            "Range": f"bytes={start}-{end}",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        chunk_data = resp.read()
                    if len(chunk_data) == expected_len:
                        return idx, start, chunk_data
                except Exception:
                    time.sleep(min(2.0 * (attempt + 1), 10.0))
            raise RuntimeError(f"Failed downloading DREAM chunk {idx} after 8 retries.")

        todo = [i for i in range(n_chunks) if i not in done_set]
        print(f"[DOWN] DREAM2020 ({len(todo)}/{n_chunks} chunks, 3.26 GB)...")
        with part.open("r+b") as fh, concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_fetch_chunk, i) for i in todo]
            for fut in concurrent.futures.as_completed(futs):
                idx, start, data = fut.result()
                fh.seek(start)
                fh.write(data)
                done_set.add(idx)
                if len(done_set) % 50 == 0 or len(done_set) == n_chunks:
                    fh.flush()
                    state_path.write_text(json.dumps(sorted(done_set)))

        sha = hashlib.sha256()
        with part.open("rb") as fh:
            while True:
                buf = fh.read(4 * 1024 * 1024)
                if not buf:
                    break
                sha.update(buf)
        if sha.hexdigest() != DREAM_SND_SHA256:
            raise RuntimeError(f"DREAM SHA-256 mismatch: {sha.hexdigest()}")
        part.rename(outer_zip)
        state_path.unlink(missing_ok=True)

    print("[UNPACK] Extracting DREAMdataset.zip...")
    with zipfile.ZipFile(outer_zip) as zf:
        zf.extract("DREAMdataset.zip", path=dream_dir)
    return inner_zip


def _extract_dream_gaze_features(session_data: dict[str, Any], *, max_frames: int = 3000) -> list[float] | None:
    """Extract [gaze_valid_ratio, on_target_gaze_ratio, eye_head_divergence_deg] from DREAM JSON."""
    eg = session_data.get("eye_gaze") or {}
    hg = session_data.get("head_gaze") or {}
    erx, ery, erz = eg.get("rx") or [], eg.get("ry") or [], eg.get("rz") or []
    hrx, hry, hrz = hg.get("rx") or [], hg.get("ry") or [], hg.get("rz") or []
    n = min(len(erx), len(ery), len(erz), max_frames)
    if n < 25:
        return None

    on_target: list[float] = []
    div_angles: list[float] = []
    valid_count = 0
    for idx in range(n):
        rx, ry, rz = erx[idx], ery[idx], erz[idx]
        if rx is None or ry is None or rz is None:
            continue
        mag = math.sqrt(rx * rx + ry * ry + rz * rz)
        if mag < 1e-6:
            continue
        ux, uy, uz = rx / mag, ry / mag, rz / mag
        valid_count += 1
        yaw = math.degrees(math.atan2(ux, abs(uz) + 1e-6))
        pitch = math.degrees(math.atan2(uy, math.hypot(ux, uz) + 1e-6))
        on_target.append(1.0 if (abs(yaw) <= 22.0 and abs(pitch) <= 35.0) else 0.0)
        if idx < len(hrx) and hrx[idx] is not None and hry[idx] is not None and hrz[idx] is not None:
            hx, hy, hz = hrx[idx], hry[idx], hrz[idx]
            hmag = math.sqrt(hx * hx + hy * hy + hz * hz)
            if hmag > 1e-6:
                dot = max(-1.0, min(1.0, (ux * hx + uy * hy + uz * hz) / hmag))
                div_angles.append(math.degrees(math.acos(dot)))

    if valid_count < 25:
        return None
    return [
        valid_count / n,
        float(np.mean(on_target)),
        float(np.median(div_angles)) if div_angles else 0.0,
    ]


def train_dream_multimodal_ados(
    datasets_dir: Path,
    models_dir: Path,
    *,
    sessions_per_child: int = 10,
    recompute: bool = False,
) -> dict[str, Any]:
    """Validate Gaze (1A) + Upper-Body Kinematics (1B) vs. ADOS severity on DREAM (61 ASD children)."""
    cfg = load_config()
    stim_cfg = cfg.tasks["stimming"]
    dream_dir = datasets_dir / "dream"
    inner_zip = _ensure_dream_dataset_zip(dream_dir)
    cache_path = dream_dir / "dream_child_features.json"

    if cache_path.is_file() and not recompute:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        child_records: list[dict[str, Any]] = cached["children"]
        total_sessions_eval = int(cached["sessions_evaluated"])
        total_sessions_in_zip = int(cached["total_sessions_in_archive"])
    else:
        with zipfile.ZipFile(inner_zip) as iz:
            by_user: dict[str, list[str]] = {}
            all_jsons = sorted(
                n for n in iz.namelist() if n.lower().endswith(".json") and "__MACOSX" not in n
            )
            total_sessions_in_zip = len(all_jsons)
            for name in all_jsons:
                by_user.setdefault(name.split("/")[0], []).append(name)

            selected: list[str] = []
            for flist in [by_user[u] for u in sorted(by_user)]:
                if len(flist) <= sessions_per_child:
                    selected.extend(flist)
                else:
                    idxs = np.linspace(0, len(flist) - 1, sessions_per_child, dtype=int)
                    selected.extend(flist[i] for i in idxs)

            def _process_raw(raw_bytes: bytes) -> dict[str, Any] | None:
                d = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                part = d.get("participant") or {}
                pre = (d.get("ados") or {}).get("preTest") or {}
                pid = part.get("id")
                if pid is None or pre.get("total") is None:
                    return None
                g_core = _extract_dream_gaze_features(d, max_frames=3000)
                if g_core is None:
                    return None
                pframes, total_f, dur_s = pose_frames_from_dream_session(
                    d, min_confidence=0.5, max_frames=3000
                )
                sres = score_pose_sequence(
                    pframes, total_f, dur_s, stim_cfg, calibrator_path=""
                )
                if not sres.completed or sres.risk_score is None:
                    return None

                w_speeds: list[float] = []
                h_speeds: list[float] = []
                prev_pts: dict[str, tuple[float, float]] | None = None
                prev_t: float | None = None
                for pf in pframes:
                    pts = pf.points
                    if "left_shoulder" in pts and "right_shoulder" in pts:
                        sw = max(
                            math.hypot(
                                pts["left_shoulder"][0] - pts["right_shoulder"][0],
                                pts["left_shoulder"][1] - pts["right_shoulder"][1],
                            ),
                            50.0,
                        )
                        if prev_pts is not None and prev_t is not None:
                            dt = pf.timestamp_s - prev_t
                            if 0.01 < dt <= 0.25:
                                for wk in ("left_wrist", "right_wrist"):
                                    if wk in pts and wk in prev_pts:
                                        w_speeds.append(
                                            math.hypot(
                                                pts[wk][0] - prev_pts[wk][0],
                                                pts[wk][1] - prev_pts[wk][1],
                                            )
                                            / (sw * dt)
                                        )
                                if "nose" in pts and "nose" in prev_pts:
                                    h_speeds.append(
                                        math.hypot(
                                            pts["nose"][0] - prev_pts["nose"][0],
                                            pts["nose"][1] - prev_pts["nose"][1],
                                        )
                                        / (sw * dt)
                                    )
                        prev_pts, prev_t = pts, pf.timestamp_s

                return {
                    "pid": int(pid),
                    "condition": str(d.get("condition", "")),
                    "age_months": float(part.get("ageInMonths") or 0.0),
                    "ados_total": float(pre["total"]),
                    "ados_comm": float(pre.get("communication", 0.0)),
                    "ados_inter": float(pre.get("interaction", 0.0)),
                    "ados_stereo": float(pre.get("stereotype", 0.0)),
                    "stim_risk": float(sres.risk_score),
                    "gaze_core": g_core,
                    "kin_core": [
                        float(np.median(w_speeds)) if w_speeds else 0.0,
                        float(np.percentile(w_speeds, 90)) if w_speeds else 0.0,
                        float(np.median(h_speeds)) if h_speeds else 0.0,
                    ],
                }

            session_rows: list[dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                for b0 in range(0, len(selected), 50):
                    raws = [iz.read(fn) for fn in selected[b0 : b0 + 50]]
                    for item in pool.map(_process_raw, raws):
                        if item is not None:
                            session_rows.append(item)

        by_pid: dict[int, list[dict[str, Any]]] = {}
        for row in session_rows:
            by_pid.setdefault(row["pid"], []).append(row)

        child_records = []
        for pid in sorted(by_pid):
            grp = by_pid[pid]
            child_records.append(
                {
                    "pid": pid,
                    "condition": grp[0]["condition"],
                    "age_months": grp[0]["age_months"],
                    "n_sessions": len(grp),
                    "ados_total": grp[0]["ados_total"],
                    "ados_comm": grp[0]["ados_comm"],
                    "ados_inter": grp[0]["ados_inter"],
                    "ados_stereo": grp[0]["ados_stereo"],
                    "median_stim_risk": float(np.median([x["stim_risk"] for x in grp])),
                    "gaze_core": [float(v) for v in np.median([x["gaze_core"] for x in grp], axis=0)],
                    "kin_core": [float(v) for v in np.median([x["kin_core"] for x in grp], axis=0)],
                }
            )
        total_sessions_eval = len(session_rows)
        cache_path.write_text(
            json.dumps(
                {
                    "total_sessions_in_archive": total_sessions_in_zip,
                    "sessions_evaluated": total_sessions_eval,
                    "children": child_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    Xg = np.asarray([c["gaze_core"] for c in child_records], dtype=np.float64)
    Xk = np.asarray([c["kin_core"] for c in child_records], dtype=np.float64)
    Xboth = np.hstack([Xg, Xk])
    y_tot = np.asarray([c["ados_total"] for c in child_records], dtype=np.float64)
    y_st = np.asarray([c["ados_stereo"] for c in child_records], dtype=np.float64)
    y_cm = np.asarray([c["ados_comm"] for c in child_records], dtype=np.float64)
    conds = [c["condition"] for c in child_records]

    cv5 = KFold(n_splits=5, shuffle=True, random_state=42)

    def _eval_ridge(X_mat: np.ndarray, y_vec: np.ndarray) -> dict[str, float]:
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30.0))])
        preds = cross_val_predict(pipe, X_mat, y_vec, cv=cv5)
        pr = pearsonr(y_vec, preds)
        return {
            "pearson_r": round(float(pr.statistic), 4),
            "p_value": round(float(pr.pvalue), 4),
            "mae": round(float(mean_absolute_error(y_vec, preds)), 3),
        }

    ados_total_cv = {
        "gaze_only": _eval_ridge(Xg, y_tot),
        "upper_body_kin_only": _eval_ridge(Xk, y_tot),
        "combined_gaze_plus_kin": _eval_ridge(Xboth, y_tot),
    }
    ados_stereo_cv = {
        "upper_body_kin_only": _eval_ridge(Xk, y_st),
        "combined_gaze_plus_kin": _eval_ridge(Xboth, y_st),
    }
    ados_comm_cv = {
        "combined_gaze_plus_kin": _eval_ridge(Xboth, y_cm),
    }

    univariate = {
        "wrist_speed_med_vs_ados_total": {
            "r": round(float(pearsonr(Xk[:, 0], y_tot).statistic), 4),
            "p": round(float(pearsonr(Xk[:, 0], y_tot).pvalue), 4),
        },
        "head_speed_med_vs_ados_stereotype": {
            "r": round(float(pearsonr(Xk[:, 2], y_st).statistic), 4),
            "p": round(float(pearsonr(Xk[:, 2], y_st).pvalue), 4),
        },
        "eye_head_div_vs_ados_total": {
            "r": round(float(pearsonr(Xg[:, 2], y_tot).statistic), 4),
            "p": round(float(pearsonr(Xg[:, 2], y_tot).pvalue), 4),
        },
        "on_target_gaze_vs_ados_total": {
            "r": round(float(pearsonr(Xg[:, 1], y_tot).statistic), 4),
            "p": round(float(pearsonr(Xg[:, 1], y_tot).pvalue), 4),
        },
    }

    pipe_final = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30.0))]).fit(Xboth, y_tot)
    pipe_stereo = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30.0))]).fit(Xk, y_st)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "dream_multimodal_ados_model.joblib"
    joblib.dump(
        {
            "dataset": "The DREAM Dataset (SND snd1156-1/1, DOI: 10.5878/17p8-6k13)",
            "ados_total_regressor": pipe_final,
            "ados_stereotype_regressor": pipe_stereo,
            "feature_names": [
                "gaze_valid_ratio",
                "on_target_gaze_ratio",
                "eye_head_divergence_deg",
                "wrist_speed_med",
                "wrist_speed_p90",
                "head_speed_med",
            ],
            "n_children": len(child_records),
            "sessions_evaluated": total_sessions_eval,
            "cv_ados_total": ados_total_cv,
            "cv_ados_stereotype": ados_stereo_cv,
        },
        model_path,
    )

    return {
        "dataset": "The DREAM Dataset (DOI: 10.5878/17p8-6k13)",
        "n_children_asd": len(child_records),
        "n_sht_human_therapist": sum(1 for c in conds if c == "SHT"),
        "n_ret_robot": sum(1 for c in conds if c == "RET"),
        "total_sessions_in_archive": total_sessions_in_zip,
        "sessions_evaluated": total_sessions_eval,
        "age_months_range": [
            round(min(c["age_months"] for c in child_records), 1),
            round(max(c["age_months"] for c in child_records), 1),
        ],
        "median_stimming_physics_risk": round(
            float(np.median([c["median_stim_risk"] for c in child_records])), 2
        ),
        "cv_5fold_ados_total": ados_total_cv,
        "cv_5fold_ados_stereotype": ados_stereo_cv,
        "cv_5fold_ados_comm": ados_comm_cv,
        "univariate_biomarkers": univariate,
        "model_path": str(model_path),
        "note": "ASD-only clinical severity cohort (0 TD controls); validates simultaneous Gaze + Upper-Body kinematics vs ADOS-G.",
    }


def train_dryad_balance_calibrator(datasets_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Train Station 3 gait-posture calibrator on Dryad 3D Kinect + RGB MediaPipe (50 ASD vs 50 TD)."""
    dryad_root = datasets_dir / "dryad_kinect" / "Dataset"
    asd_dir = dryad_root / "Autism" / "children with ASD"
    td_dir = dryad_root / "Typical"
    if not asd_dir.is_dir() or not td_dir.is_dir():
        return {
            "dataset": "Dryad 3D Kinect Gait & Full Body Movement (DOI: 10.5061/dryad.s7h44j150)",
            "status": "not_downloaded",
            "note": "Place manually downloaded Dataset-2.rar extracted under data/datasets/dryad_kinect/Dataset/.",
        }

    cfg = load_config()
    bal_cfg = cfg.tasks["balance"]

    kin_feats: list[list[float]] = []
    rgb_feats: list[list[float]] = []
    raw_physics_scores: list[float] = []
    labels: list[int] = []

    print("[DRYAD] Evaluating 50 ASD + 50 TD original non-augmented children (Kinect v2 + RGB MediaPipe)...")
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
            raw_physics_scores.append(float(k_res.risk_score))
            labels.append(y_lbl)

    X_kin = np.asarray(kin_feats, dtype=np.float64)
    X_rgb = np.asarray(rgb_feats, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_rgb = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))]
    )
    pipe_kin = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))]
    )

    oof_rgb = cross_val_predict(pipe_rgb, X_rgb, y, cv=cv, method="predict_proba")[:, 1]
    oof_kin = cross_val_predict(pipe_kin, X_kin, y, cv=cv, method="predict_proba")[:, 1]

    # Strict cross-sensor out-of-fold transfer verification (zero child overlap)
    x_k2r = np.zeros(len(y), dtype=np.float64)
    x_r2k = np.zeros(len(y), dtype=np.float64)
    for tr, te in cv.split(X_rgb, y):
        pipe_kin.fit(X_kin[tr], y[tr])
        x_k2r[te] = pipe_kin.predict_proba(X_rgb[te])[:, 1]
        pipe_rgb.fit(X_rgb[tr], y[tr])
        x_r2k[te] = pipe_rgb.predict_proba(X_kin[te])[:, 1]

    auc_rgb = float(roc_auc_score(y, oof_rgb))
    auc_kin = float(roc_auc_score(y, oof_kin))
    auc_k2r = float(roc_auc_score(y, x_k2r))
    auc_r2k = float(roc_auc_score(y, x_r2k))
    raw_phys_auc = float(roc_auc_score(y, raw_physics_scores))

    # Fit live calibrator on RGB MediaPipe PoseLandmarker Lite features (matches live webcam sensor)
    pipe_rgb.fit(X_rgb, y)
    probs_td = pipe_rgb.predict_proba(X_rgb[y == 0])[:, 1]
    probs_asd = pipe_rgb.predict_proba(X_rgb[y == 1])[:, 1]
    p_zero = float(np.percentile(probs_td, 15))
    p_high = float(max(np.percentile(probs_asd, 95), p_zero + 0.25))

    models_dir.mkdir(parents=True, exist_ok=True)
    jb_path = models_dir / "balance_calibrator.joblib"
    js_path = models_dir / "balance_calibrator.json"
    bal_payload = {
        "dataset": "Dryad 3D Kinect + RGB Gait ASD vs TD (DOI: 10.5061/dryad.s7h44j150)",
        "model": pipe_rgb,
        "feature_names": list(BALANCE_CAL_FEATURE_NAMES),
        "p_zero": p_zero,
        "p_high": p_high,
        "cv_5fold_roc_auc_rgb_mediapipe": round(auc_rgb, 4),
        "cv_5fold_roc_auc_kinect_v2": round(auc_kin, 4),
        "cross_sensor_kinect_to_rgb_auc": round(auc_k2r, 4),
        "cross_sensor_rgb_to_kinect_auc": round(auc_r2k, 4),
        "n_subjects": int(len(y)),
        "n_asd": int(np.sum(y == 1)),
        "n_td": int(np.sum(y == 0)),
    }
    joblib.dump(bal_payload, jb_path)
    export_calibrator_json(bal_payload, model_key="model", json_path=js_path)

    return {
        "dataset": "Dryad 3D Kinect Gait & Full Body Movement (DOI: 10.5061/dryad.s7h44j150)",
        "n_subjects": int(len(y)),
        "n_asd": int(np.sum(y == 1)),
        "n_td": int(np.sum(y == 0)),
        "feature_names": list(BALANCE_CAL_FEATURE_NAMES),
        "raw_physics_roc_auc": round(raw_phys_auc, 4),
        "cv_5fold_roc_auc_rgb_mediapipe": round(auc_rgb, 4),
        "cv_5fold_roc_auc_kinect_v2": round(auc_kin, 4),
        "cross_sensor_kinect_to_rgb_auc": round(auc_k2r, 4),
        "cross_sensor_rgb_to_kinect_auc": round(auc_r2k, 4),
        "asd_median_features_rgb": {
            k: round(float(np.median(X_rgb[y == 1, j])), 4) for j, k in enumerate(BALANCE_CAL_FEATURE_NAMES)
        },
        "td_median_features_rgb": {
            k: round(float(np.median(X_rgb[y == 0, j])), 4) for j, k in enumerate(BALANCE_CAL_FEATURE_NAMES)
        },
        "calibrator_path": str(js_path),
        "note": (
            "Evaluated strictly on 100 original non-augmented children (50 ASD / 50 TD; augmentation/1..7 excluded). "
            "Trained on 4 sensor-invariant arm-guard posture features extracted with live MediaPipe PoseLandmarker Lite "
            "and cross-sensor verified against Kinect v2 3D ground truth."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public datasets and train SenseGuard calibrators.")
    parser.add_argument("--datasets-dir", type=Path, default=project_root() / "data" / "datasets")
    parser.add_argument("--models-dir", type=Path, default=project_root() / "models")
    parser.add_argument("--clips-per-class", type=int, default=20, help="YouTube clips per AV-ASD/SSBD+/StimASD bucket.")
    parser.add_argument("--only-dream", action="store_true", help="Run only DREAM multi-modal ADOS validation and merge into report.")
    parser.add_argument("--recompute-dream", action="store_true", help="Re-extract DREAM per-child features from DREAMdataset.zip.")
    parser.add_argument("--only-dryad", action="store_true", help="Run only Dryad Station 3 balance calibration and merge into report.")
    parser.add_argument("--only-audio", action="store_true", help="Run only AVSRT 1D/3D and Zenodo TD prosody calibration and merge into report.")
    args = parser.parse_args()

    report_path = args.datasets_dir / "calibration_report.json"
    if args.only_dream:
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        report["dream_multimodal_ados"] = train_dream_multimodal_ados(
            args.datasets_dir, args.models_dir, recompute=args.recompute_dream
        )
    elif args.only_dryad:
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        report["dryad_balance_gait"] = train_dryad_balance_calibrator(args.datasets_dir, args.models_dir)
    elif args.only_audio:
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        report["avsrt_autism"] = train_avsrt_audio_calibrator(args.datasets_dir, args.models_dir)
        report["zenodo_child_speech"] = benchmark_zenodo_child_speech(args.datasets_dir)
    else:
        avsrt_report = train_avsrt_audio_calibrator(args.datasets_dir, args.models_dir)
        asdspeech_report = train_asdspeech_severity_model(args.datasets_dir, args.models_dir)
        zenodo_speech_report = benchmark_zenodo_child_speech(args.datasets_dir)
        gaze_report = train_eye_tracking_calibrator(args.datasets_dir, args.models_dir)
        video_report = benchmark_av_asd_and_ssbd(
            args.datasets_dir, args.models_dir, clips_per_class=args.clips_per_class
        )
        dryad_report = train_dryad_balance_calibrator(args.datasets_dir, args.models_dir)
        dream_report = train_dream_multimodal_ados(
            args.datasets_dir, args.models_dir, recompute=args.recompute_dream
        )
        report = {
            "eye_tracking_gaze": gaze_report,
            "avsrt_autism": avsrt_report,
            "asdspeech": asdspeech_report,
            "zenodo_child_speech": zenodo_speech_report,
            "video_behavior_benchmarks": video_report,
            "dryad_balance_gait": dryad_report,
            "dream_multimodal_ados": dream_report,
        }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== CALIBRATION & BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
