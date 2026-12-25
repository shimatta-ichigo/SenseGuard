"""Station 2: Auditory response latency (VAD) and Librosa vocal prosody analysis."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from senseguard.capture.audio_io import load_wav
from senseguard.config import project_root
from senseguard.modules.calibrator_io import load_calibrator
from senseguard.modules.vad import compute_silero_frame_probs
from senseguard.schemas import TaskResult


@lru_cache(maxsize=4)
def _load_rt_calibrator(path_str: str) -> dict[str, Any] | None:
    return load_calibrator(path_str, model_key="model_1d")


def _calibrated_latency_risk(
    response_latency_ms: float,
    grace_ms: float,
    timeout_ms: float,
    calibrator: dict[str, Any] | None,
) -> tuple[float, float | None]:
    """Compute 0-100 latency risk via AVSRT-calibrated 1D logistic curve or linear ramp."""
    if response_latency_ms <= grace_ms:
        if calibrator is not None:
            return 0.0, float(calibrator["p_at_nt_baseline"])
        return 0.0, None

    if calibrator is not None:
        model = calibrator["model_1d"]
        p_base = float(calibrator["p_at_nt_baseline"])
        ratio_obs = max(1.0, response_latency_ms / max(grace_ms, 1.0))
        ratio_max = max(1.01, timeout_ms / max(grace_ms, 1.0))
        p_obs = float(model.predict_proba([[ratio_obs]])[0, 1])
        p_max = float(model.predict_proba([[ratio_max]])[0, 1])
        risk = 100.0 * float(np.clip((p_obs - p_base) / max(p_max - p_base, 1e-6), 0.0, 1.0))
        return risk, p_obs

    span = max(timeout_ms - grace_ms, 1.0)
    return 100.0 * float(np.clip((response_latency_ms - grace_ms) / span, 0.0, 1.0)), None


def _calibrated_multitrial_latency_risk(
    valid_latencies_ms: list[float],
    total_cues: int,
    grace_ms: float,
    timeout_ms: float,
    calibrator: dict[str, Any] | None,
) -> tuple[float, float, float, float, float | None]:
    """Compute 0-100 multi-trial latency risk using AVSRT 3-feature [median_rt, iqr_rt, miss_rate].

    Takes max(risk_1d, risk_3d) so uniformly slow responses (zero IQR) cannot be
    masked by the slight collinear median-RT suppressor in unconstrained 3D logistic
    regression, while high RT variability or missed cues elevate risk via model_3d.
    """
    n_cues = max(total_cues, 1)
    n_resp = len(valid_latencies_ms)
    miss_rate = float(1.0 - (n_resp / n_cues))

    if n_resp == 0:
        p_all_miss: float | None = None
        if calibrator is not None and "model_3d" in calibrator:
            ratio_max = max(1.01, timeout_ms / max(grace_ms, 1.0))
            nt_iqr_ratio = float(calibrator.get("nt_iqr_ratio_median", 0.381))
            p_all_miss = float(
                calibrator["model_3d"].predict_proba([[ratio_max, nt_iqr_ratio, 1.0]])[0, 1]
            )
        return 100.0, float(timeout_ms), 0.0, 1.0, p_all_miss

    med_lat = float(np.median(valid_latencies_ms))
    iqr_lat = (
        float(np.percentile(valid_latencies_ms, 75) - np.percentile(valid_latencies_ms, 25))
        if n_resp >= 2
        else 0.0
    )

    risk_1d, p_1d = _calibrated_latency_risk(med_lat, grace_ms, timeout_ms, calibrator)

    if calibrator is not None and "model_3d" in calibrator:
        model = calibrator["model_3d"]
        med_ratio = max(1.0, med_lat / max(grace_ms, 1.0))
        nt_iqr_ratio = float(calibrator.get("nt_iqr_ratio_median", 0.381))
        # When fewer than 2 cues responded or a cue was missed, do not reward missing cues with artificial 0 IQR
        iqr_ratio_raw = (iqr_lat / max(grace_ms, 1.0)) if n_resp >= 2 else nt_iqr_ratio
        iqr_ratio_eff = max(iqr_ratio_raw, nt_iqr_ratio) if miss_rate > 0.0 else iqr_ratio_raw
        p_base = float(
            calibrator.get(
                "p_at_nt_baseline_3d",
                model.predict_proba([[1.0, nt_iqr_ratio, 0.0]])[0, 1],
            )
        )
        ratio_max = max(1.01, timeout_ms / max(grace_ms, 1.0))
        iqr_max = max(0.5, (timeout_ms - grace_ms) / max(grace_ms, 1.0))
        p_max = float(model.predict_proba([[ratio_max, iqr_max, 1.0]])[0, 1])
        p_obs = float(model.predict_proba([[med_ratio, iqr_ratio_eff, miss_rate]])[0, 1])
        if med_lat <= grace_ms and iqr_ratio_raw <= nt_iqr_ratio and miss_rate == 0.0:
            risk_3d = 0.0
        else:
            risk_3d = 100.0 * float(np.clip((p_obs - p_base) / max(p_max - p_base, 1e-6), 0.0, 1.0))
        return max(risk_1d, risk_3d), med_lat, iqr_lat, miss_rate, p_obs

    blended = float(np.clip((1.0 - miss_rate) * risk_1d + miss_rate * 100.0, 0.0, 100.0))
    return blended, med_lat, iqr_lat, miss_rate, p_1d


def _frame_rms(samples: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    if len(samples) < frame_len:
        return np.asarray([float(np.sqrt(np.mean(samples**2)))], dtype=np.float64)
    n_frames = 1 + (len(samples) - frame_len) // hop_len
    rms = np.empty(n_frames, dtype=np.float64)
    for idx in range(n_frames):
        start = idx * hop_len
        seg = samples[start : start + frame_len]
        rms[idx] = float(np.sqrt(np.mean(seg * seg)))
    return rms


def _find_sustained_onset_ms(
    active: np.ndarray,
    frame_times_ms: np.ndarray,
    stimulus_onset_ms: float,
    min_consecutive_frames: int = 8,
    timeout_ms: float = 3000.0,
    search_start_ms: float | None = None,
) -> float | None:
    """Return onset timestamp (ms) of the first sustained vocal burst post-cue."""
    run = 0
    run_start_ms: float | None = None
    effective_start_ms = (
        max(stimulus_onset_ms, search_start_ms)
        if search_start_ms is not None
        else stimulus_onset_ms
    )
    max_time_ms = stimulus_onset_ms + timeout_ms

    for is_active, t_ms in zip(active, frame_times_ms, strict=True):
        if t_ms < effective_start_ms:
            continue
        if t_ms > max_time_ms:
            break
        if is_active:
            if run == 0:
                run_start_ms = float(t_ms)
            run += 1
            if run >= min_consecutive_frames:
                return run_start_ms
        else:
            run = 0
            run_start_ms = None
    return None


def analyze_audio_signal(
    samples: np.ndarray,
    sample_rate: int,
    cfg: dict[str, Any],
    *,
    stimulus_onset_ms: float | None = None,
    stimulus_onsets_ms: Sequence[float] | None = None,
    cue_duration_ms: float = 0.0,
    calibrator_path: str | Path | None = None,
    silero_model_path: str | Path | None = None,
) -> TaskResult:
    """Analyze contactless child audio for single or multi-trial cue latency and vocal prosody."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration_s = float(len(audio) / sample_rate) if sample_rate > 0 else 0.0
    if sample_rate <= 0 or duration_s < 0.5:
        return TaskResult(
            task_name="audio",
            completed=False,
            risk_score=None,
            confidence=0.0,
            duration_s=round(max(0.0, duration_s), 2),
            error_reason="Audio recording too short (< 0.5 s) for analysis.",
        )

    cues_ms: list[float]
    if stimulus_onsets_ms is not None and len(stimulus_onsets_ms) > 0:
        cues_ms = sorted(float(c) for c in stimulus_onsets_ms)
    elif stimulus_onset_ms is not None:
        cues_ms = [float(stimulus_onset_ms)]
    else:
        cues_ms = []
    has_cues = len(cues_ms) > 0
    first_cue_ms = cues_ms[0] if has_cues else None

    max_abs = float(np.max(np.abs(audio)))
    if not has_cues and max_abs < 1e-4:
        return TaskResult(
            task_name="audio",
            completed=False,
            risk_score=None,
            confidence=0.0,
            duration_s=round(duration_s, 2),
            error_reason="Silent audio buffer; verify microphone connection.",
        )

    frame_len = max(64, int(round(0.025 * sample_rate)))
    hop_len = max(32, int(round(0.010 * sample_rate)))
    rms = _frame_rms(audio, frame_len, hop_len)
    frame_times_ms = np.arange(len(rms), dtype=np.float64) * (hop_len * 1000.0 / sample_rate)

    if first_cue_ms is not None and first_cue_ms >= 200.0:
        baseline_mask = frame_times_ms < first_cue_ms
        noise_floor = (
            float(np.median(rms[baseline_mask]))
            if np.any(baseline_mask)
            else float(np.percentile(rms, 20))
        )
    else:
        noise_floor = float(np.percentile(rms, 20))

    min_floor = float(cfg.get("min_noise_floor_rms", 0.005))
    mult = float(cfg.get("vad_energy_multiplier", 2.5))
    vad_threshold = max(min_floor, noise_floor * mult)
    rms_active = rms > vad_threshold

    vad_backend_req = str(cfg.get("vad_backend", "silero")).lower()
    silero_thresh = float(cfg.get("silero_threshold", 0.45))
    vad_backend_used = "rms"
    max_speech_prob: float | None = None

    if vad_backend_req == "silero":
        vad_path = (
            Path(silero_model_path)
            if silero_model_path is not None
            else (project_root() / "models" / "silero_vad.onnx")
        )
        speech_probs = compute_silero_frame_probs(audio, sample_rate, frame_times_ms, vad_path)
        if speech_probs is not None:
            active = rms_active & (speech_probs >= silero_thresh)
            vad_backend_used = "silero_onnx"
            max_speech_prob = float(np.max(speech_probs)) if len(speech_probs) else 0.0
        else:
            active = rms_active
            vad_backend_used = "rms_fallback"
    else:
        active = rms_active

    grace_ms = float(cfg.get("latency_grace_ms", 800.0))
    timeout_ms = float(cfg.get("latency_timeout_ms", 3000.0))
    echo_guard_ms = float(cfg.get("chime_echo_guard_ms", 80.0))
    blank_windows_ms: list[tuple[float, float]] = (
        [(c_ms, c_ms + cue_duration_ms + echo_guard_ms) for c_ms in cues_ms]
        if (has_cues and cue_duration_ms > 0.0)
        else []
    )
    post_cue_start_ms: float | None = None
    if first_cue_ms is not None:
        post_cue_start_ms = (
            first_cue_ms + cue_duration_ms + echo_guard_ms
            if cue_duration_ms > 0.0
            else first_cue_ms
        )

    cal_file = (
        Path(calibrator_path)
        if calibrator_path is not None
        else (project_root() / "models" / "audio_rt_calibrator.json")
    )
    calibrator = _load_rt_calibrator(str(cal_file))

    responded = False
    response_latency_ms: float | None = None
    response_latency_iqr_ms: float | None = None
    miss_rate: float | None = None
    responded_count: int | None = None
    trial_latencies_ms: list[float] = []
    avsrt_prob: float | None = None
    latency_risk = 0.0
    multi_trial_mode = len(cues_ms) > 1

    if len(cues_ms) == 1:
        onset_ms = _find_sustained_onset_ms(
            active,
            frame_times_ms,
            cues_ms[0],
            min_consecutive_frames=8,
            timeout_ms=timeout_ms,
            search_start_ms=post_cue_start_ms,
        )
        if onset_ms is None:
            responded = False
            response_latency_ms = timeout_ms
            latency_risk = 100.0
        else:
            responded = True
            response_latency_ms = max(0.0, onset_ms - cues_ms[0])
            latency_risk, avsrt_prob = _calibrated_latency_risk(
                response_latency_ms, grace_ms, timeout_ms, calibrator
            )
    elif multi_trial_mode:
        for idx, c_ms in enumerate(cues_ms):
            search_start = (
                c_ms + cue_duration_ms + echo_guard_ms if cue_duration_ms > 0.0 else c_ms
            )
            eff_timeout = (
                min(timeout_ms, max(0.0, cues_ms[idx + 1] - c_ms - 20.0))
                if idx + 1 < len(cues_ms)
                else timeout_ms
            )
            onset_ms = _find_sustained_onset_ms(
                active,
                frame_times_ms,
                c_ms,
                min_consecutive_frames=8,
                timeout_ms=eff_timeout,
                search_start_ms=search_start,
            )
            if onset_ms is not None:
                trial_latencies_ms.append(max(0.0, onset_ms - c_ms))

        responded_count = len(trial_latencies_ms)
        responded = responded_count > 0
        (
            latency_risk,
            response_latency_ms,
            response_latency_iqr_ms,
            miss_rate,
            avsrt_prob,
        ) = _calibrated_multitrial_latency_risk(
            trial_latencies_ms,
            len(cues_ms),
            grace_ms,
            timeout_ms,
            calibrator,
        )

    # Extract active speech samples strictly outside every chime echo-blanking window
    sample_mask = np.zeros(len(audio), dtype=bool)
    min_sample_idx = int(round((post_cue_start_ms or 0.0) * sample_rate / 1000.0))
    for idx, is_active in enumerate(active):
        if not is_active:
            continue
        start = idx * hop_len
        end = min(len(audio), start + frame_len)
        if end <= min_sample_idx:
            continue
        sample_mask[max(start, min_sample_idx) : end] = True

    for b_start_ms, b_end_ms in blank_windows_ms:
        s0 = max(0, int(round(b_start_ms * sample_rate / 1000.0)))
        s1 = min(len(audio), int(round(b_end_ms * sample_rate / 1000.0)))
        if s1 > s0:
            sample_mask[s0:s1] = False

    voiced_audio = audio[sample_mask]
    voiced_duration_s = float(len(voiced_audio) / sample_rate)

    f0_min = float(cfg.get("f0_min_hz", 120.0))
    f0_max = float(cfg.get("f0_max_hz", 600.0))
    expected_iqr = float(cfg.get("expected_pitch_iqr_hz", 21.5))

    f0_median_hz = 0.0
    f0_iqr_hz = 0.0
    mean_onset_strength = 0.0
    mean_zcr = 0.0
    mfcc1_std = 0.0

    if voiced_duration_s >= 0.25:
        f0, _, _ = librosa.pyin(
            voiced_audio,
            fmin=f0_min,
            fmax=f0_max,
            sr=sample_rate,
            frame_length=min(2048, len(voiced_audio)),
        )
        valid_f0 = f0[np.isfinite(f0) & (f0 > 0.0)]
        if len(valid_f0) >= 5:
            f0_median_hz = float(np.median(valid_f0))
            f0_iqr_hz = float(np.percentile(valid_f0, 75) - np.percentile(valid_f0, 25))
            prosody_risk = 100.0 * float(np.clip(1.0 - f0_iqr_hz / max(expected_iqr, 1.0), 0.0, 1.0))
        else:
            prosody_risk = 65.0

        onset_env = librosa.onset.onset_strength(y=voiced_audio, sr=sample_rate)
        mean_onset_strength = float(np.mean(onset_env)) if len(onset_env) else 0.0
        zcr = librosa.feature.zero_crossing_rate(y=voiced_audio)
        mean_zcr = float(np.mean(zcr)) if zcr.size else 0.0
        n_fft = min(512, len(voiced_audio))
        mfcc = librosa.feature.mfcc(y=voiced_audio, sr=sample_rate, n_mfcc=13, n_fft=n_fft)
        mfcc1_std = float(np.std(mfcc[1])) if mfcc.shape[0] > 1 else 0.0
    else:
        prosody_risk = 75.0

    if has_cues:
        w_lat = float(cfg.get("latency_weight", 0.60))
        w_pro = float(cfg.get("prosody_weight", 0.40))
        total_w = max(w_lat + w_pro, 1e-6)
        risk_score = (w_lat * latency_risk + w_pro * prosody_risk) / total_w
    else:
        risk_score = prosody_risk

    snr_ratio = float(np.max(rms)) / max(noise_floor, 1e-6)
    confidence = round(float(np.clip(snr_ratio / 6.0, 0.2, 1.0)), 3)

    metrics: dict[str, float | int | str | bool] = {
        "voiced_duration_s": round(voiced_duration_s, 2),
        "f0_median_hz": round(f0_median_hz, 2),
        "f0_iqr_hz": round(f0_iqr_hz, 2),
        "mean_onset_strength": round(mean_onset_strength, 3),
        "mean_zcr": round(mean_zcr, 4),
        "mfcc1_std": round(mfcc1_std, 3),
        "noise_floor_rms": round(noise_floor, 5),
        "prosody_risk": round(prosody_risk, 2),
        "vad_backend_used": vad_backend_used,
    }
    if max_speech_prob is not None:
        metrics["max_speech_prob"] = round(max_speech_prob, 4)
    if cue_duration_ms > 0.0 and post_cue_start_ms is not None:
        metrics["chime_echo_blank_end_ms"] = round(post_cue_start_ms, 1)
    if has_cues:
        metrics["cue_count"] = len(cues_ms)
        metrics["responded"] = responded
        metrics["response_latency_ms"] = round(float(response_latency_ms or 0.0), 1)
        metrics["latency_risk"] = round(latency_risk, 2)
        if multi_trial_mode:
            metrics["responded_count"] = int(responded_count or 0)
            metrics["response_latency_iqr_ms"] = round(float(response_latency_iqr_ms or 0.0), 1)
            metrics["miss_rate"] = round(float(miss_rate or 0.0), 4)
            metrics["trial_latencies_ms"] = ", ".join(f"{v:.0f}" for v in trial_latencies_ms) if trial_latencies_ms else "none"
        if calibrator is not None:
            mode_tag = "3D" if (multi_trial_mode and "model_3d" in calibrator) else "1D"
            metrics["rt_calibrator"] = f"AVSRT-Autism {mode_tag} (n={calibrator.get('n_subjects', '?')})"
        if avsrt_prob is not None:
            metrics["avsrt_asd_prob"] = round(avsrt_prob, 4)

    return TaskResult(
        task_name="audio",
        completed=True,
        risk_score=round(float(np.clip(risk_score, 0.0, 100.0)), 2),
        confidence=confidence,
        duration_s=round(duration_s, 2),
        metrics=metrics,
        series={
            "t_s": [round(float(t / 1000.0), 3) for t in frame_times_ms],
            "rms": [round(float(v), 5) for v in rms],
        },
        notes="VAD multi-trial reaction latency + Librosa F0 IQR/MFCC vocalization analysis."
        if multi_trial_mode
        else "VAD reaction latency + Librosa F0 IQR/MFCC vocalization analysis.",
    )


def analyze_audio_file(
    wav_path: str | Path,
    cfg: dict[str, Any],
    *,
    target_sr: int = 16000,
    stimulus_onset_ms: float | None = None,
    stimulus_onsets_ms: Sequence[float] | None = None,
    cue_duration_ms: float = 0.0,
) -> TaskResult:
    """Load a WAV recording (or public speech benchmark file) and analyze audio."""
    capture = load_wav(wav_path, target_sr=target_sr)
    return analyze_audio_signal(
        capture.samples,
        capture.sample_rate,
        cfg,
        stimulus_onset_ms=stimulus_onset_ms,
        stimulus_onsets_ms=stimulus_onsets_ms,
        cue_duration_ms=cue_duration_ms,
    )
