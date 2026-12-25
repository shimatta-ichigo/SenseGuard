"""Sequential station orchestrator for live capture or offline replay sessions."""

from __future__ import annotations

import time
from pathlib import Path

from senseguard.capture.audio_io import (
    AudioProgressCallback,
    generate_chime_wav,
    load_wav,
    record_with_prompt,
)
from senseguard.capture.preview import FrameCallback, draw_header_banner
from senseguard.capture.video_stream import iter_video_frames
from senseguard.config import AppConfig, load_config, project_root
from senseguard.fusion.scoring import fuse_session
from senseguard.modules.audio import analyze_audio_signal
from senseguard.modules.balance import analyze_balance_video
from senseguard.modules.gaze import analyze_gaze_video
from senseguard.modules.stimming import analyze_stimming_video
from senseguard.reporting.excel_export import DEFAULT_EXCEL_FILENAME, upsert_session_to_excel
from senseguard.reporting.pdf_export import render_session_pdf_bytes
from senseguard.schemas import CalibrationProfile, SessionReport, TaskResult, sanitize_session_name


def run_gaze_station(
    cfg: AppConfig,
    *,
    video_source: int | str | Path | None = None,
    calib: CalibrationProfile | None = None,
    max_duration_s: float | None = None,
    frame_callback: FrameCallback | None = None,
) -> TaskResult:
    src = cfg.hardware.gaze_camera_index if video_source is None else video_source
    task_cfg = cfg.tasks["gaze"]
    limit = max_duration_s if max_duration_s is not None else float(task_cfg["default_duration_s"])
    return analyze_gaze_video(
        src,
        cfg.models.face_landmarker_path,
        task_cfg,
        calib=calib,
        width=cfg.hardware.frame_width,
        height=cfg.hardware.frame_height,
        target_fps=cfg.hardware.target_fps,
        fourcc=cfg.hardware.fourcc,
        max_duration_s=limit if isinstance(src, int) else max_duration_s,
        frame_callback=frame_callback,
    )


def run_stimming_station(
    cfg: AppConfig,
    *,
    video_source: int | str | Path | None = None,
    max_duration_s: float | None = None,
    frame_callback: FrameCallback | None = None,
) -> TaskResult:
    src = cfg.hardware.stimming_camera_index if video_source is None else video_source
    task_cfg = cfg.tasks["stimming"]
    limit = max_duration_s if max_duration_s is not None else float(task_cfg["default_duration_s"])
    return analyze_stimming_video(
        src,
        cfg.models.pose_landmarker_path,
        task_cfg,
        width=cfg.hardware.frame_width,
        height=cfg.hardware.frame_height,
        target_fps=cfg.hardware.target_fps,
        fourcc=cfg.hardware.fourcc,
        max_duration_s=limit if isinstance(src, int) else max_duration_s,
        frame_callback=frame_callback,
    )


def run_audio_station(
    cfg: AppConfig,
    *,
    wav_source: str | Path | None = None,
    stimulus_onset_ms: float | None = None,
    stimulus_onsets_ms: list[float] | tuple[float, ...] | None = None,
    record_duration_s: float | None = None,
    cue_times_s: list[float] | tuple[float, ...] | None = None,
    save_wav_path: str | Path | None = None,
    level_callback: AudioProgressCallback | None = None,
) -> TaskResult:
    task_cfg = cfg.tasks["audio"]
    if wav_source is not None:
        capture = load_wav(wav_source, target_sr=cfg.hardware.audio_sample_rate)
        onset = stimulus_onset_ms
        onsets = tuple(float(x) for x in stimulus_onsets_ms) if stimulus_onsets_ms else ()
    else:
        prompt_path = project_root() / "data" / "prompts" / "name_call_chime.wav"
        if not prompt_path.is_file():
            generate_chime_wav(prompt_path, sample_rate=cfg.hardware.audio_sample_rate)
        dur = (
            float(record_duration_s)
            if record_duration_s is not None
            else float(task_cfg.get("multi_cue_duration_s", 15.0))
        )
        raw_cues = (
            list(cue_times_s)
            if cue_times_s is not None
            else [float(x) for x in task_cfg.get("multi_cue_times_s", [1.0, 5.5, 10.0])]
        )
        valid_cues = [t for t in raw_cues if 0.0 <= t < max(dur - 1.0, 0.5)]
        if not valid_cues:
            valid_cues = [min(1.0, max(0.2, dur * 0.15))]
        capture = record_with_prompt(
            record_duration_s=dur,
            pre_cue_silence_s=valid_cues[0],
            cue_times_s=valid_cues,
            prompt_wav_path=prompt_path,
            sample_rate=cfg.hardware.audio_sample_rate,
            channels=cfg.hardware.audio_channels,
            device_index=cfg.hardware.audio_device_index,
            output_wav_path=save_wav_path,
            level_callback=level_callback,
        )
        onset = capture.stimulus_onset_ms
        onsets = capture.stimulus_onsets_ms

    return analyze_audio_signal(
        capture.samples,
        capture.sample_rate,
        task_cfg,
        stimulus_onset_ms=onset,
        stimulus_onsets_ms=onsets if len(onsets) > 1 else None,
        cue_duration_ms=capture.cue_duration_ms,
        silero_model_path=cfg.models.silero_vad_path,
    )


def run_balance_station(
    cfg: AppConfig,
    *,
    video_source: int | str | Path | None = None,
    max_duration_s: float | None = None,
    frame_callback: FrameCallback | None = None,
) -> TaskResult:
    src = cfg.hardware.balance_camera_index if video_source is None else video_source
    task_cfg = cfg.tasks["balance"]
    limit = max_duration_s if max_duration_s is not None else float(task_cfg["default_duration_s"])
    return analyze_balance_video(
        src,
        cfg.models.pose_landmarker_path,
        task_cfg,
        width=cfg.hardware.frame_width,
        height=cfg.hardware.frame_height,
        target_fps=cfg.hardware.target_fps,
        fourcc=cfg.hardware.fourcc,
        max_duration_s=limit if isinstance(src, int) else max_duration_s,
        frame_callback=frame_callback,
    )


def preview_camera_stream(
    cfg: AppConfig,
    *,
    camera_index: int = 0,
    duration_s: float = 5.0,
    frame_callback: FrameCallback,
) -> int:
    """Stream raw camera frames with a framing banner for setup checks."""
    t0 = time.monotonic()
    count = 0
    for vf in iter_video_frames(
        camera_index,
        width=cfg.hardware.frame_width,
        height=cfg.hardware.frame_height,
        target_fps=cfg.hardware.target_fps,
        fourcc=cfg.hardware.fourcc,
        max_duration_s=duration_s,
    ):
        count += 1
        elapsed_s = time.monotonic() - t0
        canvas = draw_header_banner(
            vf.frame_bgr.copy(),
            f"CAMERA {camera_index}: FRAMING PREVIEW",
            (235, 200, 70),
            elapsed_s,
            duration_s,
        )
        if frame_callback(canvas, elapsed_s) is False:
            break
    return count


def _unique_session_stem(sessions_dir: Path, base_stem: str) -> str:
    clean_base = sanitize_session_name(base_stem)
    candidate = clean_base
    suffix = 2
    while (sessions_dir / f"{candidate}.json").exists():
        candidate = f"{clean_base}_{suffix}"
        suffix += 1
    return candidate


def finalize_and_save_session(
    tasks: dict[str, TaskResult],
    *,
    cfg: AppConfig | None = None,
    child_id: str = "anonymous",
    age_years: int | None = None,
    gender: str | None = None,
    session_name: str | None = None,
    source_mode: str = "live",
    sessions_dir: str | Path | None = None,
) -> tuple[SessionReport, Path]:
    """Run decision-level fusion and write the SessionReport JSON to disk."""
    app_cfg = cfg or load_config()
    out_dir = Path(sessions_dir) if sessions_dir else (project_root() / "data" / "sessions")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = fuse_session(
        tasks,
        app_cfg.fusion,
        child_id=child_id,
        age_years=age_years,
        gender=gender,
        source_mode=source_mode,
        session_id=session_name,
        disclaimer=app_cfg.disclaimer,
    )
    report.session_id = _unique_session_stem(out_dir, report.session_id)
    saved_path = report.save_json(out_dir / f"{report.session_id}.json")
    try:
        pdf_bytes = render_session_pdf_bytes(
            report,
            low_max=app_cfg.fusion.low_max,
            medium_max=app_cfg.fusion.medium_max,
        )
        (out_dir / f"{report.session_id}.pdf").write_bytes(pdf_bytes)
    except Exception:
        pass
    try:
        upsert_session_to_excel(
            report,
            out_dir / DEFAULT_EXCEL_FILENAME,
            low_max=app_cfg.fusion.low_max,
            medium_max=app_cfg.fusion.medium_max,
        )
    except Exception:
        pass
    return report, saved_path
