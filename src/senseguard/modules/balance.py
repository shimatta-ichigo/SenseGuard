"""Station 3: Balance beam walk postural sway and step-off detection."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

from senseguard.capture.preview import FrameCallback
from senseguard.config import project_root
from senseguard.modules.calibrator_io import load_calibrator
from senseguard.modules.pose_utils import PoseFrame, extract_pose_frames_from_video
from senseguard.schemas import TaskResult

BALANCE_CAL_FEATURE_NAMES = (
    "elbow_angle_mean",
    "elbow_asym_mean",
    "wrist_height_mean",
    "arm_spread_std",
)


@lru_cache(maxsize=4)
def _load_balance_calibrator(path_str: str) -> dict[str, Any] | None:
    return load_calibrator(path_str, model_key="model")


def _angle_2d_deg(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float | None:
    ba_x, ba_y = a[0] - b[0], a[1] - b[1]
    bc_x, bc_y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(ba_x, ba_y)
    n2 = math.hypot(bc_x, bc_y)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_v = max(-1.0, min(1.0, (ba_x * bc_x + ba_y * bc_y) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def extract_balance_arm_posture_features(
    pose_frames: list[PoseFrame],
    *,
    min_valid_frames: int = 5,
) -> dict[str, float] | None:
    """Extract 4 sensor-invariant 2D arm-guard posture features shared by Kinect v2 and RGB MediaPipe.

    Coordinates are converted to isotropic aspect-corrected Euclidean space via
    PoseFrame.aspect_ratio before computing angles and torso-normalized heights.
    """
    elbow_means: list[float] = []
    elbow_asyms: list[float] = []
    wrist_heights: list[float] = []
    arm_spreads: list[float] = []

    req = (
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
    )
    for pf in pose_frames:
        pts = pf.points
        if any(k not in pts for k in req):
            continue
        ar = pf.aspect_ratio if pf.aspect_ratio > 0.0 else 1.0

        def _iso(key: str) -> tuple[float, float]:
            px, py = pts[key]
            return (px * ar, py)

        ls, rs = _iso("left_shoulder"), _iso("right_shoulder")
        le, re = _iso("left_elbow"), _iso("right_elbow")
        lw, rw = _iso("left_wrist"), _iso("right_wrist")
        lh, rh = _iso("left_hip"), _iso("right_hip")

        sh_w = max(math.hypot(ls[0] - rs[0], ls[1] - rs[1]), 1e-4)
        sh_mx, sh_my = 0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1])
        hp_mx, hp_my = 0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1])
        torso_h = max(math.hypot(sh_mx - hp_mx, sh_my - hp_my), 1e-4)

        a_l = _angle_2d_deg(ls, le, lw)
        a_r = _angle_2d_deg(rs, re, rw)
        if a_l is None or a_r is None:
            continue

        elbow_means.append(0.5 * (a_l + a_r))
        elbow_asyms.append(abs(a_l - a_r))
        wrist_heights.append(0.5 * ((lw[1] - sh_my) / torso_h + (rw[1] - sh_my) / torso_h))
        arm_spreads.append(abs(lw[0] - rw[0]) / sh_w)

    if len(elbow_means) < min_valid_frames:
        return None

    return {
        "elbow_angle_mean": float(np.mean(elbow_means)),
        "elbow_asym_mean": float(np.mean(elbow_asyms)),
        "wrist_height_mean": float(np.mean(wrist_heights)),
        "arm_spread_std": float(np.std(arm_spreads)),
    }


def score_balance_sequence(
    pose_frames: list[PoseFrame],
    total_frames: int,
    duration_s: float,
    cfg: dict[str, Any],
    *,
    calibrator_path: str | Path | None = None,
) -> TaskResult:
    """Compute lateral hip sway, shoulder tilt, arm spread, and beam step-offs."""
    if total_frames <= 0 or duration_s <= 0.0:
        return TaskResult(
            task_name="balance",
            completed=False,
            risk_score=None,
            confidence=0.0,
            duration_s=0.0,
            error_reason="No video frames captured during balance beam station.",
        )

    valid_records: list[tuple[float, float, float, float, float, float | None, float | None]] = []
    for pf in pose_frames:
        pts = pf.points
        required = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")
        if any(k not in pts for k in required):
            continue

        lhx, lhy = pts["left_hip"]
        rhx, rhy = pts["right_hip"]
        lsx, lsy = pts["left_shoulder"]
        rsx, rsy = pts["right_shoulder"]

        hip_mid_x = 0.5 * (lhx + rhx)
        hip_mid_y = 0.5 * (lhy + rhy)
        sh_mid_x = 0.5 * (lsx + rsx)
        sh_mid_y = 0.5 * (lsy + rsy)

        torso_h = max(math.hypot(hip_mid_x - sh_mid_x, hip_mid_y - sh_mid_y), 1e-3)
        shoulder_w = max(math.hypot(lsx - rsx, lsy - rsy), 1e-3)
        tilt_deg = abs(math.degrees(math.atan2(lsy - rsy, abs(lsx - rsx) + 1e-6)))

        arm_spread = 0.0
        if "left_wrist" in pts and "right_wrist" in pts:
            arm_spread = abs(pts["left_wrist"][0] - pts["right_wrist"][0]) / shoulder_w

        l_ank_x = pts["left_ankle"][0] if "left_ankle" in pts else None
        r_ank_x = pts["right_ankle"][0] if "right_ankle" in pts else None
        valid_records.append(
            (pf.timestamp_s, hip_mid_x, torso_h, tilt_deg, arm_spread, l_ank_x, r_ank_x)
        )

    if len(valid_records) < 10:
        detection_ratio = len(valid_records) / max(total_frames, 1)
        return TaskResult(
            task_name="balance",
            completed=False,
            risk_score=None,
            confidence=round(detection_ratio, 3),
            duration_s=round(duration_s, 2),
            error_reason="Insufficient full-body hip/shoulder landmarks for balance analysis.",
        )

    # Guard against transient multi-person pose swaps and vertical perspective collapse.
    med_torso_h = float(np.median([r[2] for r in valid_records]))
    torso_floor = max(1e-3, 0.50 * med_torso_h)
    raw_xs = np.asarray([r[1] for r in valid_records], dtype=np.float64)
    filtered_records = [
        rec
        for idx, rec in enumerate(valid_records)
        if abs(
            rec[1]
            - float(np.median(raw_xs[max(0, idx - 4) : min(len(valid_records), idx + 5)]))
        )
        <= 0.65 * max(med_torso_h, 1e-3)
    ]
    if len(filtered_records) < 10:
        detection_ratio = len(filtered_records) / max(total_frames, 1)
        return TaskResult(
            task_name="balance",
            completed=False,
            risk_score=None,
            confidence=round(detection_ratio, 3),
            duration_s=round(duration_s, 2),
            error_reason="Insufficient stable torso tracking for balance analysis.",
        )

    # Local +/-1.25s linear baseline removes smooth walking pan while preserving >0.4 Hz wobble.
    ts_arr = np.asarray([r[0] for r in filtered_records], dtype=np.float64)
    hx_arr = np.asarray([r[1] for r in filtered_records], dtype=np.float64)
    local_baseline = np.empty_like(hx_arr)
    for idx in range(len(ts_arr)):
        mask = np.abs(ts_arr - ts_arr[idx]) <= 1.25
        if np.count_nonzero(mask) >= 5:
            t_loc = ts_arr[mask] - ts_arr[idx]
            x_loc = hx_arr[mask]
            mean_x = float(np.mean(x_loc))
            mean_t = float(np.mean(t_loc))
            tc = t_loc - mean_t
            denom = float(np.dot(tc, tc))
            slope = float(np.dot(tc, x_loc - mean_x)) / denom if denom > 1e-9 else 0.0
            local_baseline[idx] = mean_x - slope * mean_t
        else:
            local_baseline[idx] = hx_arr[idx]

    beam_half_norm = float(cfg.get("beam_half_width_norm", 0.45))
    max_sway_std = float(cfg.get("max_sway_std_norm", 0.22))
    max_tilt_deg = float(cfg.get("max_shoulder_tilt_deg", 15.0))
    step_off_penalty = float(cfg.get("step_off_penalty", 25.0))

    t_series: list[float] = []
    sway_series: list[float] = []
    tilts: list[float] = []
    arm_spreads: list[float] = []
    step_off_count = 0
    last_step_off_t = -10.0

    for idx, (t_s, hip_x, torso_h, tilt_deg, arm_spread, l_ank_x, r_ank_x) in enumerate(filtered_records):
        scale_h = max(torso_h, torso_floor)
        bx = float(local_baseline[idx])
        sway_norm = (hip_x - bx) / scale_h
        t_series.append(round(t_s, 3))
        sway_series.append(round(sway_norm, 4))
        tilts.append(tilt_deg)
        if arm_spread > 0.0:
            arm_spreads.append(arm_spread)

        out_of_beam = False
        for ank_x in (l_ank_x, r_ank_x):
            if ank_x is not None and abs(ank_x - bx) / scale_h > beam_half_norm:
                out_of_beam = True
                break
        if out_of_beam and (t_s - last_step_off_t) >= 0.4:
            step_off_count += 1
            last_step_off_t = t_s

    sway_std_norm = float(np.std(sway_series))
    mean_tilt = float(np.mean(tilts))
    mean_arm_spread = float(np.mean(arm_spreads)) if arm_spreads else 0.0

    sway_score = 100.0 * min(1.0, sway_std_norm / max(max_sway_std, 1e-6))
    tilt_score = 100.0 * min(1.0, mean_tilt / max(max_tilt_deg, 1e-6))
    step_score = min(100.0, step_off_count * step_off_penalty)

    physics_risk = float(np.clip(0.50 * sway_score + 0.25 * tilt_score + 0.25 * step_score, 0.0, 100.0))
    risk_score = round(physics_risk, 2)

    arm_posture = extract_balance_arm_posture_features(pose_frames)
    cal_file = (
        str(calibrator_path)
        if calibrator_path is not None
        else str(project_root() / "models" / "balance_calibrator.json")
    )
    calibrator = _load_balance_calibrator(cal_file)
    dryad_prob: float | None = None
    if arm_posture is not None and calibrator is not None:
        feat_vec = np.asarray(
            [[arm_posture[k] for k in BALANCE_CAL_FEATURE_NAMES]],
            dtype=np.float64,
        )
        dryad_prob = float(calibrator["model"].predict_proba(feat_vec)[0, 1])
        p_zero = float(calibrator.get("p_zero", 0.20))
        p_high = float(calibrator.get("p_high", 0.85))
        gait_cal_risk = 100.0 * float(
            np.clip((dryad_prob - p_zero) / max(p_high - p_zero, 1e-3), 0.0, 1.0)
        )
        risk_score = round(float(np.clip(0.65 * physics_risk + 0.35 * gait_cal_risk, 0.0, 100.0)), 2)

    detection_ratio = len(filtered_records) / max(total_frames, 1)
    confidence = round(min(1.0, detection_ratio / 0.80), 3)

    metrics: dict[str, float | int | str | bool] = {
        "sway_std_norm": round(sway_std_norm, 4),
        "mean_shoulder_tilt_deg": round(mean_tilt, 2),
        "mean_arm_spread_norm": round(mean_arm_spread, 3),
        "step_off_count": step_off_count,
        "detection_ratio": round(detection_ratio, 4),
    }
    if arm_posture is not None:
        metrics["elbow_angle_mean_deg"] = round(arm_posture["elbow_angle_mean"], 2)
        metrics["elbow_asym_mean_deg"] = round(arm_posture["elbow_asym_mean"], 2)
        metrics["wrist_height_mean_norm"] = round(arm_posture["wrist_height_mean"], 4)
        metrics["arm_spread_std_norm"] = round(arm_posture["arm_spread_std"], 4)
    if dryad_prob is not None and calibrator is not None:
        metrics["dryad_gait_asd_prob"] = round(dryad_prob, 4)
        metrics["balance_calibrator"] = f"Dryad-Kinect-RGB (n={calibrator.get('n_subjects', 100)})"

    return TaskResult(
        task_name="balance",
        completed=True,
        risk_score=risk_score,
        confidence=confidence,
        duration_s=round(duration_s, 2),
        metrics=metrics,
        series={
            "t_s": t_series,
            "lateral_sway_norm": sway_series,
        },
        notes="Frontal-plane lateral hip sway, shoulder tilt, step-offs, and Dryad gait-posture calibration.",
    )


def analyze_balance_video(
    source: int | str | Path,
    model_path: str | Path,
    cfg: dict[str, Any],
    *,
    width: int = 640,
    height: int = 480,
    target_fps: int = 15,
    fourcc: str = "MJPG",
    max_duration_s: float | None = None,
    frame_stride: int = 1,
    frame_callback: FrameCallback | None = None,
) -> TaskResult:
    """Run MediaPipe PoseLandmarker Lite sequentially on the balance beam station."""
    pose_frames, total_frames, duration_s = extract_pose_frames_from_video(
        source,
        model_path,
        width=width,
        height=height,
        target_fps=target_fps,
        fourcc=fourcc,
        max_duration_s=max_duration_s,
        frame_stride=frame_stride,
        frame_callback=frame_callback,
        station_label="BALANCE",
    )
    return score_balance_sequence(pose_frames, total_frames, duration_s, cfg)
