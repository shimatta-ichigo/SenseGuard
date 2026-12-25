"""Station 1B: Repetitive movement (stimming) periodicity detection."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from senseguard.capture.preview import FrameCallback
from senseguard.config import project_root
from senseguard.modules.calibrator_io import load_calibrator
from senseguard.modules.pose_utils import PoseFrame, extract_pose_frames_from_video
from senseguard.schemas import TaskResult

STIMMING_CHANNELS = (
    "left_wrist_x",
    "left_wrist_y",
    "right_wrist_x",
    "right_wrist_y",
    "nose_x",
    "nose_y",
)


@lru_cache(maxsize=4)
def _load_stimming_calibrator(path_str: str) -> dict[str, Any] | None:
    return load_calibrator(path_str, model_key="model")


def _extract_normalized_channels(
    pose_frames: list[PoseFrame],
) -> tuple[np.ndarray, dict[str, np.ndarray], list[tuple[float, float]]]:
    """Convert PoseFrame landmarks into body-scale-normalized channels and jump intervals."""
    raw_seq: list[tuple[float, float, float, float, dict[str, tuple[float, float]]]] = []
    scales: list[float] = []

    for pf in pose_frames:
        pts = pf.points
        if "left_shoulder" not in pts or "right_shoulder" not in pts:
            continue
        lsx, lsy = pts["left_shoulder"]
        rsx, rsy = pts["right_shoulder"]
        shoulder_w = math.hypot(lsx - rsx, lsy - rsy)
        mid_x, mid_y = 0.5 * (lsx + rsx), 0.5 * (lsy + rsy)

        torso_len = 0.0
        if "left_hip" in pts and "right_hip" in pts:
            lhx, lhy = pts["left_hip"]
            rhx, rhy = pts["right_hip"]
            torso_len = math.hypot(mid_x - 0.5 * (lhx + rhx), mid_y - 0.5 * (lhy + rhy))

        head_dist = (
            math.hypot(pts["nose"][0] - mid_x, pts["nose"][1] - mid_y)
            if "nose" in pts
            else 0.0
        )
        # Composite scale prevents 1/shoulder_w division blow-up when a child turns sideways.
        scale_f = max(shoulder_w, 0.55 * torso_len, 0.85 * head_dist)
        scales.append(scale_f)
        raw_seq.append((pf.timestamp_s, mid_x, mid_y, scale_f, pts))

    if not raw_seq:
        empty_t = np.asarray([], dtype=np.float64)
        return empty_t, {ch: np.asarray([], dtype=np.float64) for ch in STIMMING_CHANNELS}, []

    med_scale = float(np.median(scales))
    scale_floor = max(1e-3, 0.70 * med_scale)

    # Filter transient 1-2 frame multi-person pose swaps against rolling 9-frame torso center.
    xs = np.asarray([row[1] for row in raw_seq], dtype=np.float64)
    ys = np.asarray([row[2] for row in raw_seq], dtype=np.float64)
    kept: list[tuple[float, float, float, float, dict[str, tuple[float, float]]]] = []
    for i, row in enumerate(raw_seq):
        lo = max(0, i - 4)
        hi = min(len(raw_seq), i + 5)
        rmx = float(np.median(xs[lo:hi]))
        rmy = float(np.median(ys[lo:hi]))
        if math.hypot(row[1] - rmx, row[2] - rmy) <= 0.85 * max(med_scale, 1e-3):
            kept.append(row)

    times: list[float] = []
    raw_channels: dict[str, list[float]] = {ch: [] for ch in STIMMING_CHANNELS}
    jump_intervals: list[tuple[float, float]] = []

    for i, (ts, mid_x, mid_y, scale_f, pts) in enumerate(kept):
        scale = max(scale_f, scale_floor)
        if i > 0:
            prev_ts, prev_mx, prev_my = kept[i - 1][0], kept[i - 1][1], kept[i - 1][2]
            dt = max(0.0, ts - prev_ts)
            jump_thresh = max(0.75, 2.0 * dt) * scale
            if math.hypot(mid_x - prev_mx, mid_y - prev_my) > jump_thresh:
                jump_intervals.append((prev_ts, ts))

        times.append(ts)
        for side in ("left", "right"):
            key = f"{side}_wrist"
            if key in pts:
                wx, wy = pts[key]
                raw_channels[f"{key}_x"].append((wx - mid_x) / scale)
                raw_channels[f"{key}_y"].append((wy - mid_y) / scale)
            else:
                raw_channels[f"{key}_x"].append(math.nan)
                raw_channels[f"{key}_y"].append(math.nan)

        if "nose" in pts:
            nx, ny = pts["nose"]
            raw_channels["nose_x"].append((nx - mid_x) / scale)
            raw_channels["nose_y"].append((ny - mid_y) / scale)
        else:
            raw_channels["nose_x"].append(math.nan)
            raw_channels["nose_y"].append(math.nan)

    t_arr = np.asarray(times, dtype=np.float64)
    ch_arrays = {ch: np.asarray(vals, dtype=np.float64) for ch, vals in raw_channels.items()}
    return t_arr, ch_arrays, jump_intervals


def _interpolate_nans(t_raw: np.ndarray, values: np.ndarray, t_uniform: np.ndarray) -> np.ndarray | None:
    valid = np.isfinite(values)
    if np.count_nonzero(valid) < max(6, len(values) // 4):
        return None
    return np.interp(t_uniform, t_raw[valid], values[valid])


def _merge_intervals(intervals: list[tuple[float, float]], gap_s: float = 0.55) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + gap_s:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def score_pose_sequence(
    pose_frames: list[PoseFrame],
    total_frames: int,
    duration_s: float,
    cfg: dict[str, Any],
    *,
    calibrator_path: str | Path | None = None,
) -> TaskResult:
    """Detect sustained 1.5-6.0 Hz repetitive upper-body movements and score risk."""
    window_s = float(cfg.get("window_seconds", 3.0))
    step_s = float(cfg.get("step_seconds", 0.5))
    min_freq_hz = float(cfg.get("min_freq_hz", 1.5))
    max_freq_hz = float(cfg.get("max_freq_hz", 6.0))
    min_amp = float(cfg.get("min_normalized_amplitude", 0.25))
    min_periodicity = float(cfg.get("min_periodicity_ratio", 0.45))
    min_peak_conc = float(cfg.get("min_peak_concentration", 0.38))
    min_autocorr = float(cfg.get("min_autocorr", 0.25))
    min_episode_s = float(cfg.get("min_episode_duration_s", 2.0))
    sat_ratio = float(cfg.get("risk_saturation_ratio", 0.25))

    if total_frames <= 0 or duration_s < window_s:
        return TaskResult(
            task_name="stimming",
            completed=False,
            risk_score=None,
            confidence=0.0,
            duration_s=round(max(0.0, duration_s), 2),
            error_reason=f"Clip too short ({duration_s:.1f}s < {window_s:.1f}s analysis window).",
        )

    t_raw, ch_arrays, jump_intervals = _extract_normalized_channels(pose_frames)
    if len(t_raw) < 12:
        return TaskResult(
            task_name="stimming",
            completed=False,
            risk_score=None,
            confidence=round(len(t_raw) / max(total_frames, 1), 3),
            duration_s=round(duration_s, 2),
            error_reason="Insufficient upper-body shoulder landmarks detected.",
        )

    fs_hz = 15.0
    t_uniform = np.arange(float(t_raw[0]), float(t_raw[-1]) + 1e-6, 1.0 / fs_hz)
    n_win = max(16, int(round(window_s * fs_hz)))
    n_step = max(1, int(round(step_s * fs_hz)))
    if len(t_uniform) < n_win:
        return TaskResult(
            task_name="stimming",
            completed=False,
            risk_score=None,
            confidence=round(len(t_raw) / max(total_frames, 1), 3),
            duration_s=round(duration_s, 2),
            error_reason="Insufficient resampled pose duration for periodicity FFT.",
        )

    uniform_channels: dict[str, np.ndarray] = {}
    for name, arr in ch_arrays.items():
        interp = _interpolate_nans(t_raw, arr, t_uniform)
        if interp is not None:
            uniform_channels[name] = interp

    if not uniform_channels:
        return TaskResult(
            task_name="stimming",
            completed=False,
            risk_score=None,
            confidence=round(len(t_raw) / max(total_frames, 1), 3),
            duration_s=round(duration_s, 2),
            error_reason="No valid wrist or nose trajectories tracked.",
        )

    hann = np.hanning(n_win)
    freqs = np.fft.rfftfreq(n_win, d=1.0 / fs_hz)
    band_mask = (freqs >= min_freq_hz) & (freqs <= max_freq_hz)
    ac_mask = freqs > 0.25

    x_idx = np.arange(n_win, dtype=np.float64)
    x_centered = x_idx - float(np.mean(x_idx))
    x_denom = max(float(np.dot(x_centered, x_centered)), 1e-12)
    lag_lo = max(2, int(round(fs_hz / max(max_freq_hz, 0.5))))
    lag_hi = min(n_win - 2, max(lag_lo + 1, int(round(fs_hz / max(min_freq_hz, 0.5)))))

    positive_windows: list[tuple[float, float]] = []
    window_times: list[float] = []
    window_band_ratios: list[float] = []
    window_prods: list[float] = []
    window_pk3s: list[float] = []
    window_acfs: list[float] = []
    window_ptps: list[float] = []
    detected_freqs: list[float] = []
    hit_channels: list[str] = []

    for start_idx in range(0, len(t_uniform) - n_win + 1, n_step):
        end_idx = start_idx + n_win
        w_start_s = float(t_uniform[start_idx])
        w_end_s = float(t_uniform[end_idx - 1])
        w_mid_s = 0.5 * (w_start_s + w_end_s)

        # Skip windows containing a multi-person swap or camera scene cut.
        if any((jt0 >= w_start_s - 0.10 and jt1 <= w_end_s + 0.10) for jt0, jt1 in jump_intervals):
            window_times.append(round(w_mid_s, 2))
            window_band_ratios.append(0.0)
            window_prods.append(0.0)
            window_pk3s.append(0.0)
            window_acfs.append(0.0)
            window_ptps.append(0.0)
            continue

        best_ratio = 0.0
        best_freq = 0.0
        best_prod = 0.0
        best_pk3 = 0.0
        best_acf = 0.0
        best_ptp = 0.0
        best_hit_score = -1.0
        hit_freq = 0.0
        hit_channel = ""
        window_hit = False

        for ch_name, sig in uniform_channels.items():
            seg = sig[start_idx:end_idx]
            seg_c = seg - float(np.mean(seg))
            slope = float(np.dot(x_centered, seg_c)) / x_denom
            detrended = seg_c - slope * x_centered
            ptp = float(np.max(detrended) - np.min(detrended))
            if ptp < min_amp:
                continue

            denom = float(np.dot(detrended, detrended))
            if denom <= 1e-12:
                continue
            max_acf = max(
                float(np.dot(detrended[:-lag], detrended[lag:]) / denom)
                for lag in range(lag_lo, lag_hi + 1)
            )
            pos_acf = max(0.0, max_acf)

            power = np.abs(np.fft.rfft(detrended * hann)) ** 2
            total_power = float(np.sum(power[ac_mask]))
            if total_power <= 1e-12:
                continue

            band_pow = power[band_mask]
            band_power = float(np.sum(band_pow))
            ratio = band_power / total_power
            pk_conc = 0.0
            cand_freq = 0.0
            if np.any(band_mask):
                pk_idx = int(np.argmax(band_pow))
                lo_bin = max(0, pk_idx - 1)
                hi_bin = min(len(band_pow), pk_idx + 2)
                pk_conc = float(np.sum(band_pow[lo_bin:hi_bin])) / total_power
                cand_freq = float(freqs[band_mask][pk_idx])

            prod = ratio * pk_conc * pos_acf
            if prod > best_prod:
                best_prod = prod
                best_pk3 = pk_conc
                best_acf = pos_acf
                best_ptp = min(ptp, 5.0)
            if ratio > best_ratio:
                best_ratio = ratio
                if cand_freq > 0.0:
                    best_freq = cand_freq

            if ratio >= min_periodicity and pk_conc >= min_peak_conc and max_acf >= min_autocorr:
                window_hit = True
                hit_score = pk_conc * max_acf
                if hit_score > best_hit_score and cand_freq > 0.0:
                    best_hit_score = hit_score
                    hit_freq = cand_freq
                    hit_channel = ch_name

        window_times.append(round(w_mid_s, 2))
        window_band_ratios.append(round(best_ratio, 4))
        window_prods.append(best_prod)
        window_pk3s.append(best_pk3)
        window_acfs.append(best_acf)
        window_ptps.append(best_ptp)
        if window_hit:
            positive_windows.append((w_start_s, w_end_s))
            chosen_f = hit_freq if hit_freq > 0.0 else best_freq
            if chosen_f > 0.0:
                detected_freqs.append(chosen_f)
            if hit_channel:
                hit_channels.append(hit_channel)

    merged = _merge_intervals(positive_windows, gap_s=step_s + 0.05)
    episodes = [(s, e) for s, e in merged if (e - s) >= min_episode_s]
    stimming_duration_s = sum(e - s for s, e in episodes)
    stimming_ratio = min(1.0, stimming_duration_s / max(duration_s, 1e-6))
    physics_risk = min(100.0, 100.0 * (stimming_ratio / max(sat_ratio, 1e-6)))

    hit_frac = len(positive_windows) / max(len(window_times), 1)
    max_prod = max(window_prods, default=0.0)
    p80_prod = float(np.percentile(window_prods, 80)) if window_prods else 0.0
    max_pk3 = max(window_pk3s, default=0.0)
    max_acf_val = max(window_acfs, default=0.0)
    med_ptp = float(np.median(window_ptps)) if window_ptps else 0.0

    cal_file = (
        str(calibrator_path)
        if calibrator_path is not None
        else str(project_root() / "models" / "stimming_calibrator.json")
    )
    calibrator = _load_stimming_calibrator(cal_file)
    cal_prob: float | None = None
    risk_score = round(physics_risk, 2)
    if calibrator is not None:
        feat_vec = np.asarray(
            [[hit_frac, max_prod, p80_prod, max_pk3, max_acf_val, med_ptp]],
            dtype=np.float64,
        )
        cal_prob = float(calibrator["model"].predict_proba(feat_vec)[0, 1])
        p_zero = float(calibrator.get("p_zero", 0.35))
        p_high = float(calibrator.get("p_high", 0.98))
        if len(episodes) == 0 and max_prod < 0.08:
            cal_risk = 0.0
        else:
            cal_risk = 100.0 * float(
                np.clip((cal_prob - p_zero) / max(p_high - p_zero, 1e-3), 0.0, 1.0)
            )
        risk_score = round(float(np.clip(0.35 * physics_risk + 0.65 * cal_risk, 0.0, 100.0)), 2)

    dominant_freq = round(float(np.median(detected_freqs)), 2) if detected_freqs else 0.0
    confidence = round(min(1.0, len(t_raw) / max(total_frames, 1)), 3)

    wrist_hits = sum(1 for ch in hit_channels if "wrist" in ch)
    head_hits = sum(1 for ch in hit_channels if "nose" in ch)
    if len(episodes) == 0 and (wrist_hits + head_hits) == 0:
        dominant_body_part = "none"
    elif wrist_hits > 0 and head_hits > 0 and min(wrist_hits, head_hits) >= 0.25 * max(wrist_hits, head_hits):
        dominant_body_part = "combined_upper_body"
    elif head_hits > wrist_hits:
        dominant_body_part = "head_bobbing"
    elif wrist_hits > 0:
        dominant_body_part = "arm_flapping"
    else:
        dominant_body_part = "none"

    metrics: dict[str, float | int | str | bool] = {
        "stimming_duration_s": round(stimming_duration_s, 2),
        "stimming_ratio": round(stimming_ratio, 4),
        "episode_count": len(episodes),
        "dominant_freq_hz": dominant_freq,
        "dominant_body_part": dominant_body_part,
        "window_hit_ratio": round(hit_frac, 4),
        "max_spectral_acf_product": round(max_prod, 4),
        "p80_spectral_acf_product": round(p80_prod, 4),
        "max_peak_concentration": round(max_pk3, 4),
        "max_autocorr": round(max_acf_val, 4),
        "median_detrended_ptp": round(med_ptp, 4),
        "detection_ratio": confidence,
    }
    if cal_prob is not None:
        metrics["stimming_calibrator_prob"] = round(cal_prob, 4)

    return TaskResult(
        task_name="stimming",
        completed=True,
        risk_score=risk_score,
        confidence=confidence,
        duration_s=round(duration_s, 2),
        metrics=metrics,
        series={
            "t_s": window_times,
            "periodicity_ratio": window_band_ratios,
        },
        notes="Repetitive upper-body frequency periodicity (1.5-6.0 Hz) via shoulder-normalized pose FFT.",
    )


def analyze_stimming_video(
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
    """Run MediaPipe PoseLandmarker Lite sequentially and score repetitive movements."""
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
        station_label="STIMMING",
    )
    return score_pose_sequence(pose_frames, total_frames, duration_s, cfg)
