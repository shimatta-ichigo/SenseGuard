"""SenseGuard Streamlit Dashboard: Guided 5-Step Screening UI & Animated Risk Speedometer."""

from __future__ import annotations

import html
import json
import math
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from senseguard.capture.live_service import (
    ActiveModelRunner,
    LiveCameraService,
    LiveMode,
    LiveTrialBuffer,
)
from senseguard.capture.preview import FrameCallback, draw_header_banner
from senseguard.capture.stimulus import (
    HDMIStimulusController,
    generate_default_stimulus_video,
)
from senseguard.config import AppConfig, load_config, project_root
from senseguard.fusion.scoring import fuse_session
from senseguard.fusion.taxonomy import STATION_CITATIONS, classify_station_result
from senseguard.modules.gaze import (
    GazeFrameObservation,
    calibrate_from_observations,
    verify_calibration_step,
)
from senseguard.modules.stimming import PoseFrame
from senseguard.reporting.excel_export import (
    DEFAULT_EXCEL_FILENAME,
    render_session_excel_bytes,
)
from senseguard.reporting.pdf_export import render_session_pdf_bytes
from senseguard.reporting.speedometer import render_animated_speedometer_html
from senseguard.schemas import (
    TARGET_AGE_MAX_YEARS,
    TARGET_AGE_MIN_YEARS,
    TASK_NAMES,
    CalibrationProfile,
    SessionReport,
    TaskResult,
    risk_band_for_score,
)
from senseguard.session_runner import (
    finalize_and_save_session,
    run_audio_station,
    run_balance_station,
    run_gaze_station,
    run_stimming_station,
)

StepKey = Literal["gaze", "stimming", "audio", "balance", "report"]

TASK_LABELS = {
    "gaze": "1A. Eye Gaze",
    "stimming": "1B. Movement",
    "audio": "2. Child Audio",
    "balance": "3. Balance Beam",
}

TASK_WEIGHTS_PCT = {
    "gaze": 30,
    "stimming": 30,
    "audio": 25,
    "balance": 15,
}

STEP_DEFS: tuple[tuple[StepKey, str, str], ...] = (
    ("gaze", "1. Eye Gaze", "Complete the quick 3-angle head check, then ask the child to watch the screen."),
    ("stimming", "2. Movement", "Keep the child's head, shoulders, and hands visible inside the camera frame."),
    ("audio", "3. Audio", "Keep the room quiet. Three short chimes will play while the mic listens for a response."),
    ("balance", "4. Balance", "Position the camera so the child's full body is visible while walking the beam/line."),
    ("report", "5. Final Report", "Review the overall risk speedometer, print the summary, or save PDF and Excel logs."),
)

NEXT_STEP_MAP: dict[StepKey, tuple[StepKey, str]] = {
    "gaze": ("stimming", "Next: Step 2 (Movement) ->"),
    "stimming": ("audio", "Next: Step 3 (Audio) ->"),
    "audio": ("balance", "Next: Step 4 (Balance) ->"),
    "balance": ("report", "View Final Report & Print ->"),
    "report": ("gaze", "Back to Step 1 (Eye Gaze)"),
}


def _inject_dashboard_css() -> None:
    """Apply clean, compact clinical-light layout styling so core controls stay above the fold."""
    st.markdown(
        """
        <style>
          .block-container {
            padding-top: 1.15rem !important;
            padding-bottom: 1.5rem !important;
            max-width: 1420px;
          }
          [data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem !important;
          }
          /* Keep live webcam compact so moving Risk Speedometer sits visibly right below it */
          div[data-testid="stImage"] img {
            border-radius: 12px;
            border: 1px solid #cbd5e1;
            max-height: 315px;
            object-fit: contain;
            background: #0f172a;
          }
          .sg-header {
            text-align: center;
            margin-bottom: 0.45rem;
          }
          .sg-header h1 {
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            color: #0f172a !important;
            margin: 0 0 0.15rem 0 !important;
            letter-spacing: -0.01em;
          }
          .sg-header p {
            color: #475569;
            font-size: 0.86rem;
            margin: 0;
          }
          .sg-instruction-bar {
            background: #eef4fb;
            border: 1px solid #bfdbfe;
            border-radius: 10px;
            padding: 8px 14px;
            margin: 6px 0 12px 0;
            text-align: center;
            color: #1e3a5f;
            font-size: 0.88rem;
            font-weight: 500;
          }
          .sg-col-title {
            text-align: center;
            font-weight: 700;
            font-size: 0.76rem;
            letter-spacing: 0.06em;
            color: #64748b;
            text-transform: uppercase;
            margin-bottom: 6px;
          }
          .sg-calib-strip {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 8px 12px;
            margin-bottom: 8px;
          }
          .sg-cam-placeholder {
            background: #0f172a;
            color: #cbd5e1;
            border-radius: 12px;
            padding: 48px 20px;
            text-align: center;
            font-size: 0.9rem;
            border: 1px solid #334155;
            margin-bottom: 10px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _get_camera_service() -> LiveCameraService:
    return LiveCameraService()


@st.cache_resource
def _get_model_runner() -> ActiveModelRunner:
    return ActiveModelRunner()


@st.cache_resource
def _get_stimulus_controller(display_env: str = ":0") -> HDMIStimulusController:
    return HDMIStimulusController(display_env=display_env)


def _resolve_gaze_stimulus_video(cfg: AppConfig) -> Path:
    configured = cfg.hardware.gaze_stimulus_video
    if configured is not None and configured.is_file():
        return configured
    fallback = project_root() / "data" / "prompts" / "gaze_stimulus_default.mp4"
    if not fallback.is_file():
        generate_default_stimulus_video(fallback)
    return fallback


def _capture_calibration_observations(
    cam_service: LiveCameraService,
    model_runner: ActiveModelRunner,
    cfg: AppConfig,
    *,
    duration_s: float = 1.5,
) -> list[GazeFrameObservation]:
    """Sample live gaze observations over a brief target fixation window."""
    obs_list: list[GazeFrameObservation] = []
    t0 = time.monotonic()
    last_seq = -1
    while (time.monotonic() - t0) < duration_s:
        got = cam_service.get_latest_frame(after_seq=last_seq, timeout_s=0.3)
        if got is None:
            continue
        last_seq, frame_bgr = got
        _, sample, _ = model_runner.process_frame(
            "gaze",
            frame_bgr,
            cfg,
            elapsed_s=time.monotonic() - t0,
            total_s=duration_s,
        )
        if isinstance(sample, GazeFrameObservation):
            obs_list.append(sample)
    return obs_list


def _encode_preview_jpeg(frame_bgr: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode preview frame as JPEG.")
    return buf.tobytes()


def _band_color(band: str) -> str:
    return {
        "Low Risk": "#166534",
        "Medium Risk": "#b45309",
        "High Risk": "#b91c1c",
    }.get(band, "#475569")


def _save_uploaded_temp(uploaded_file: object) -> Path:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return Path(tmp.name)


def _make_replay_preview_callback(
    image_slot: object,
    status_slot: object,
    *,
    min_interval_s: float = 0.04,
) -> FrameCallback:
    """Throttle annotated JPEG preview frames into a Streamlit st.empty slot."""
    last_push = -min_interval_s

    def _on_frame(frame_bgr: np.ndarray, elapsed_s: float) -> None:
        nonlocal last_push
        now = time.monotonic()
        if (now - last_push) < min_interval_s:
            return
        last_push = now
        jpg_bytes = _encode_preview_jpeg(frame_bgr)
        image_slot.image(jpg_bytes, output_format="JPEG", width=600)
        status_slot.caption(f"Analyzing video ({elapsed_s:.1f}s elapsed)...")

    return _on_frame


def _estimate_live_station_risk(
    mode: LiveMode,
    gaze_window: deque[int],
    pose_window: deque[PoseFrame],
) -> float | None:
    """Estimate instantaneous live risk [0, 100] so the speedometer needle tracks live activity."""
    if mode == "gaze":
        if not gaze_window:
            return None
        on_ratio = sum(gaze_window) / float(len(gaze_window))
        return round(max(0.0, min(100.0, (1.0 - on_ratio) * 100.0)), 1)

    if mode == "stimming":
        if len(pose_window) < 4:
            return None
        frames = list(pose_window)
        speeds: list[float] = []
        for prev_f, curr_f in zip(frames, frames[1:], strict=False):
            p1, p2 = prev_f.points, curr_f.points
            ls, rs = p2.get("left_shoulder"), p2.get("right_shoulder")
            if ls is None or rs is None:
                continue
            sw = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
            if sw < 0.03:
                continue
            joint_deltas: list[float] = []
            for key in ("left_wrist", "right_wrist", "nose"):
                a, b = p1.get(key), p2.get(key)
                if a is not None and b is not None:
                    d = math.hypot(b[0] - a[0], b[1] - a[1]) / sw
                    if d < 0.75:
                        joint_deltas.append(d)
            if joint_deltas:
                speeds.append(max(joint_deltas))
        if not speeds:
            return None
        mean_motion = float(np.mean(speeds))
        return round(max(0.0, min(100.0, (mean_motion / 0.14) * 100.0)), 1)

    if mode == "balance":
        if len(pose_window) < 4:
            return None
        hip_xs: list[float] = []
        tilts: list[float] = []
        for f in pose_window:
            pts = f.points
            ls, rs = pts.get("left_shoulder"), pts.get("right_shoulder")
            lh, rh = pts.get("left_hip"), pts.get("right_hip")
            if ls is None or rs is None or lh is None or rh is None:
                continue
            sw = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
            if sw < 0.03:
                continue
            sh_mid_x = 0.5 * (ls[0] + rs[0])
            hip_mid_x = 0.5 * (lh[0] + rh[0])
            hip_xs.append(hip_mid_x / sw)
            tilts.append(abs(sh_mid_x - hip_mid_x) / sw)
        if len(hip_xs) < 3:
            return None
        sway_std = float(np.std(hip_xs))
        mean_tilt = float(np.mean(tilts))
        live_val = (sway_std * 210.0) + (mean_tilt * 150.0)
        return round(max(0.0, min(100.0, live_val)), 1)

    return None


def _segmented_gauge_html(score: float | None, low_max: float = 33.0, medium_max: float = 66.0) -> str:
    """Compact 3-zone Low / Medium / High horizontal gauge bar with marker."""
    low_w = float(low_max)
    med_w = float(medium_max - low_max)
    high_w = max(1.0, 100.0 - float(medium_max))
    marker_html = ""
    if score is not None:
        pos = max(1.5, min(98.5, float(score)))
        marker_html = (
            f'<div style="position:absolute;top:-3px;left:calc({pos:.1f}% - 3px);'
            f'width:6px;height:16px;background:#0f172a;border:1.5px solid #ffffff;'
            f'border-radius:3px;box-shadow:0 1px 3px rgba(0,0,0,0.35);"></div>'
        )
    return (
        f'<div style="position:relative;width:100%;height:10px;border-radius:5px;'
        f'overflow:visible;display:flex;margin:6px 0 3px 0;background:#e2e8f0;">'
        f'<div style="width:{low_w:.1f}%;background:#1b7f4b;border-radius:5px 0 0 5px;"></div>'
        f'<div style="width:{med_w:.1f}%;background:#d97706;"></div>'
        f'<div style="width:{high_w:.1f}%;background:#dc2626;border-radius:0 5px 5px 0;"></div>'
        f'{marker_html}</div>'
        f'<div style="display:flex;justify-content:space-between;font-size:0.65rem;color:#64748b;">'
        f'<span>Low</span><span>Med</span><span>High</span>'
        f'</div>'
    )


def _station_side_card_html(
    task_name: str,
    res: TaskResult | None,
    *,
    weight_pct: int,
    low_max: float,
    medium_max: float,
    is_active: bool = False,
    live_metric_text: str | None = None,
    live_score_override: float | None = None,
) -> str:
    """Clean, high-contrast station percentage card for left/right flanking panels and report."""
    cls = classify_station_result(task_name, res, low_max=low_max, medium_max=medium_max)
    scored_val = (
        float(res.risk_score)
        if (res is not None and res.completed and res.risk_score is not None)
        else None
    )
    display_score = scored_val if scored_val is not None else live_score_override
    display_band = (
        cls.risk_band
        if scored_val is not None
        else (
            risk_band_for_score(display_score, low_max=low_max, medium_max=medium_max)
            if display_score is not None
            else "Pending"
        )
    )

    border_col = "#1f4e79" if is_active else "#cbd5e1"
    border_w = "2px" if is_active else "1px"
    bg_col = "#f8fbff" if is_active else "#ffffff"
    band_col = _band_color(display_band)
    risk_txt = f"{display_score:.1f}%" if display_score is not None else "--%"

    if scored_val is not None and cls.primary_pct_value is not None:
        primary_txt = f"{cls.primary_pct_label}: <b>{cls.primary_pct_value:.1f}%</b>"
    elif live_metric_text:
        primary_txt = live_metric_text
    else:
        primary_txt = "Not recorded yet"

    if scored_val is not None:
        status_pill = '<span style="font-size:0.64rem;background:#dcfce7;color:#166534;padding:1px 6px;border-radius:999px;font-weight:700;">DONE</span>'
    elif is_active:
        status_pill = '<span style="font-size:0.64rem;background:#1f4e79;color:#ffffff;padding:1px 6px;border-radius:999px;font-weight:700;">ACTIVE</span>'
    else:
        status_pill = ""

    class_line = (
        f'<b style="color:{band_col};">{html.escape(display_band)}</b> | {html.escape(cls.behavior_class)}'
        if scored_val is not None
        else f'<b style="color:{band_col};">{html.escape(display_band)}</b> | Live preview'
        if display_score is not None
        else '<span style="color:#64748b;">Awaiting 15s test</span>'
    )

    return (
        f'<div style="border:{border_w} solid {border_col};border-radius:12px;padding:10px 12px;'
        f'background:{bg_col};margin-bottom:10px;box-shadow:0 1px 3px rgba(15,23,42,0.05);">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">'
        f'<span style="font-weight:700;font-size:0.86rem;color:#0f172a;">{html.escape(TASK_LABELS[task_name])} '
        f'<span style="font-weight:500;color:#64748b;font-size:0.74rem;">({weight_pct}%)</span> {status_pill}</span>'
        f'<span style="font-weight:800;font-size:1.1rem;color:{band_col};white-space:nowrap;">{risk_txt}</span>'
        f'</div>'
        f'<div style="font-size:0.78rem;color:#334155;margin-top:3px;">{primary_txt}</div>'
        f'{_segmented_gauge_html(display_score, low_max=low_max, medium_max=medium_max)}'
        f'<div style="font-size:0.76rem;margin-top:4px;color:#0f172a;">{class_line}</div>'
        f'<div style="font-size:0.65rem;color:#64748b;margin-top:4px;line-height:1.25;">'
        f'<i>Ref: {html.escape(cls.citation_short)}</i>'
        f'</div>'
        f'</div>'
    )


def _render_direct_print_button(report: SessionReport, low_max: float, medium_max: float) -> None:
    """Render a 1-click Print button opening a clean A4 summary window and invoking window.print()."""
    rows_html = []
    for t in TASK_NAMES:
        res = report.tasks.get(t)
        cls = classify_station_result(t, res, low_max=low_max, medium_max=medium_max)
        sc = f"{res.risk_score:.1f}%" if (res and res.completed and res.risk_score is not None) else "N/A"
        pm = f"{cls.primary_pct_label}: {cls.primary_pct_value:.1f}%" if cls.primary_pct_value is not None else "Incomplete"
        rows_html.append(
            f"<tr><td><b>{html.escape(TASK_LABELS[t])}</b></td>"
            f"<td>{sc}</td><td>{html.escape(cls.risk_band)}</td>"
            f"<td>{html.escape(cls.behavior_class)}<br><small>{html.escape(pm)}</small></td>"
            f"<td><small>{html.escape(cls.citation_short)}</small></td></tr>"
        )
    overall_sc = f"{report.overall_risk_score:.1f}%" if report.overall_risk_score is not None else "Incomplete"
    flags_txt = "<br>".join(f"- {html.escape(f)}" for f in report.summary_flags) if report.summary_flags else "None"
    printable_doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>SenseGuard Screening Summary - {html.escape(report.session_id)}</title>"
        "<style>"
        "body{font-family:'Times New Roman',serif;margin:28px;color:#000;background:#fff;font-size:12pt;}"
        "h1{font-size:16pt;margin:0 0 4px 0;} h2{font-size:12pt;margin:14px 0 6px 0;}"
        "hr{border:none;border-top:1.2px solid #000;margin:8px 0;}"
        "table{width:100%;border-collapse:collapse;margin-top:8px;font-size:10pt;}"
        "th,td{padding:6px 8px;text-align:left;vertical-align:top;border-bottom:1px solid #ccc;}"
        "th{border-top:1.5px solid #000;border-bottom:1.2px solid #000;}"
        ".disc{font-size:9pt;margin-top:18px;border-top:1px solid #000;padding-top:8px;}"
        "</style></head><body>"
        "<h1>SenseGuard Early Behavioral Screening Summary</h1>"
        f"<div>Child ID: <b>{html.escape(report.child_id)}</b> | Age: <b>{report.age_years or 'N/A'} yr</b> | "
        f"Session: <b>{html.escape(report.session_id)}</b> | Date: {html.escape(report.created_at[:19].replace('T', ' '))} UTC</div><hr>"
        f"<h2>1. Overall Weighted Risk: {overall_sc} ({html.escape(report.overall_risk_band)}, {report.completed_count}/4 stations)</h2>"
        f"<div style='font-size:9.5pt;'><i>Fusion Ref: {html.escape(STATION_CITATIONS['fusion']['short'])}</i></div>"
        "<h2>2. Per-Station Percentages, Multi-Class Labels & Citations</h2>"
        "<table><thead><tr><th>Station</th><th>Risk</th><th>Band</th><th>Behavior Class & Metric</th><th>Citation</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
        f"<h2>3. Session Notices & Quality Flags</h2><div style='font-size:10pt;'>{flags_txt}</div>"
        f"<div class='disc'><b>Disclaimer:</b> {html.escape(report.disclaimer)}</div>"
        "</body></html>"
    )
    payload_json = json.dumps(printable_doc)
    components.html(
        f"""
        <button id="sgPrintBtn" style="
            width:100%;height:38px;border-radius:8px;
            border:1px solid #1f4e79;background:#1f4e79;color:#ffffff;
            font-weight:600;font-size:0.88rem;cursor:pointer;font-family:sans-serif;">
            Print Summary
        </button>
        <script>
        document.getElementById('sgPrintBtn').addEventListener('click', function() {{
            const htmlDoc = {payload_json};
            const w = window.open('', '_blank', 'width=900,height=720');
            if (!w) {{
                alert('Allow browser popups for localhost:8501 to open the print dialog.');
                return;
            }}
            w.document.open();
            w.document.write(htmlDoc);
            w.document.close();
            w.focus();
            setTimeout(function() {{ w.print(); }}, 250);
        }});
        </script>
        """,
        height=44,
    )


def _render_dataset_validation_section() -> None:
    """Display public dataset calibration summary inside Technical & Examiner Details."""
    cal_path = project_root() / "data" / "datasets" / "calibration_report.json"
    if not cal_path.is_file():
        return
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    st.markdown("#### Public Dataset Validation & Calibrated Models")
    c1, c2, c3, c4 = st.columns(4)
    et = cal.get("eye_tracking_gaze", {})
    fig = et.get("figshare_20113592", {})
    nih = et.get("nih_movie_eyetracking_15hz", {})
    av = cal.get("avsrt_autism", {})
    asd = cal.get("asdspeech", {})
    zen = cal.get("zenodo_child_speech", {})
    vb = cal.get("video_behavior_benchmarks", {})
    with c1:
        st.markdown("**1A. Eye Gaze**")
        st.caption(
            f"Figshare (n={fig.get('n_matched')}): 5-Fold AUC {fig.get('cv_5fold_roc_auc_fix_ratio')} | "
            f"NIH 15Hz (n={nih.get('n_total')}): AUC {nih.get('cv_5fold_roc_auc')}"
        )
    with c2:
        sb = vb.get("stimming_benchmark", {})
        total_stim = (sb.get("pos_completed") or 0) + (sb.get("neg_completed") or 0)
        st.markdown(f"**1B. Movement ({total_stim} clips)**")
        st.caption(
            f"AV-ASD + SSBD+ + StimASD | Raw AUC {sb.get('raw_physics_roc_auc')} -> "
            f"GroupKFold Cal AUC {sb.get('calibrated_oof_group_cv_roc_auc')}"
        )
    with c3:
        st.markdown("**2. Child Audio**")
        st.caption(
            f"AVSRT (n={av.get('n_total')}): AUC {av.get('cv_roc_auc_rt_iqr_miss')} | "
            f"ASDSpeech r={asd.get('cv_5fold_ados_pearson_r')} | "
            f"Zenodo TD Spec {zen.get('low_risk_specificity_pct')}%"
        )
    with c4:
        dry = cal.get("dryad_balance_gait", {})
        st.markdown("**3. Balance Beam**")
        st.caption(
            f"Dryad (n={dry.get('n_subjects')}): RGB MediaPipe AUC {dry.get('cv_5fold_roc_auc_rgb_mediapipe')} | "
            f"Kinect v2 AUC {dry.get('cv_5fold_roc_auc_kinect_v2')}"
        )


def _render_report_page(
    cfg: AppConfig,
    tasks_state: dict[str, TaskResult],
    *,
    child_id: str,
    age_years: int,
    custom_file_name: str,
    source_mode: str,
) -> None:
    """Step 5: Dedicated, uncluttered Final Screening Report, Printing & Excel Export."""
    report: SessionReport | None = st.session_state.get("latest_report")
    if report is None and tasks_state:
        _refresh_fused_report(
            cfg,
            tasks_state,
            child_id=child_id,
            age_years=age_years,
            custom_name=custom_file_name,
            source_mode=source_mode,
        )
        report = st.session_state.get("latest_report")

    if report is None:
        st.info("No screening stations recorded yet. Complete at least one station in Steps 1-4 to generate the final report.")
        if st.button("Go to Step 1: Eye Gaze", type="primary"):
            st.session_state["active_step"] = "gaze"
            st.rerun()
        return

    low_max = cfg.fusion.low_max
    medium_max = cfg.fusion.medium_max
    age_text = f"{report.age_years} yrs" if report.age_years is not None else "N/A"

    # Centered full-size animated speedometer
    sp_l, sp_c, sp_r = st.columns([1.0, 1.8, 1.0])
    with sp_c:
        st.markdown(
            render_animated_speedometer_html(
                report.overall_risk_score,
                report.overall_risk_band,
                prev_score=0.0,
                low_max=low_max,
                medium_max=medium_max,
                title=f"Overall Weighted Risk ({report.completed_count}/4 stations)",
                subtitle=f"Child: {report.child_id} | Age: {age_text} | Session: {report.session_id}",
                mode_badge="FINAL RESULT",
                compact=False,
                spring_easing=True,
                duration_s=0.95,
                anim_salt=f"final_{report.session_id}_{report.completed_count}",
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='text-align:center;font-size:0.74rem;color:#64748b;margin-top:6px;'>"
            f"<i>Fusion Ref: {html.escape(STATION_CITATIONS['fusion']['short'])}</i></div>",
            unsafe_allow_html=True,
        )

    st.write("")

    # Primary Save / Print / Export Strip
    excel_master = project_root() / "data" / "sessions" / DEFAULT_EXCEL_FILENAME
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        if st.button("Save Records (JSON + PDF + Excel)", type="primary", use_container_width=True):
            saved_rep, saved_path = finalize_and_save_session(
                tasks_state,
                cfg=cfg,
                child_id=child_id,
                age_years=age_years,
                session_name=custom_file_name.strip() or None,
                source_mode=source_mode,
            )
            st.session_state["latest_report"] = saved_rep
            st.success(f"Saved {saved_path.stem} (.json, .pdf) & updated {DEFAULT_EXCEL_FILENAME}")
    with a2:
        _render_direct_print_button(report, low_max=low_max, medium_max=medium_max)
    with a3:
        st.download_button(
            label="Download PDF Report",
            data=render_session_pdf_bytes(report, low_max=low_max, medium_max=medium_max),
            file_name=f"{report.session_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with a4:
        st.download_button(
            label="Download Excel (.xlsx)",
            data=render_session_excel_bytes(
                report,
                existing_excel_path=excel_master,
                low_max=low_max,
                medium_max=medium_max,
            ),
            file_name=DEFAULT_EXCEL_FILENAME,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    st.write("")
    cols = st.columns(4)
    for col, task_name in zip(cols, TASK_NAMES, strict=True):
        with col:
            st.markdown(
                _station_side_card_html(
                    task_name,
                    report.tasks.get(task_name),
                    weight_pct=TASK_WEIGHTS_PCT[task_name],
                    low_max=low_max,
                    medium_max=medium_max,
                ),
                unsafe_allow_html=True,
            )

    if report.summary_flags:
        with st.expander("Screening Notices & Data-Quality Flags", expanded=False):
            for flag in report.summary_flags:
                st.write(f"- {flag}")

    with st.expander("Technical & Examiner Details (Telemetry, Graphs, Citations & Benchmarks)", expanded=False):
        st.download_button(
            label="Download Raw Session JSON",
            data=json.dumps(report.to_dict(), indent=2),
            file_name=f"{report.session_id}.json",
            mime="application/json",
        )
        tabs = st.tabs([TASK_LABELS[name] for name in TASK_NAMES])
        for tab, task_name in zip(tabs, TASK_NAMES, strict=True):
            with tab:
                res = report.tasks.get(task_name)
                cls = classify_station_result(task_name, res, low_max=low_max, medium_max=medium_max)
                st.markdown(f"**Class:** {cls.behavior_class} | **Citation:** {cls.citation_full}")
                if res is None:
                    st.info("Station not executed in this session.")
                    continue
                st.json(res.metrics)
                if res.series and "t_s" in res.series:
                    df = pd.DataFrame(res.series).set_index("t_s")
                    if not df.empty:
                        st.line_chart(df)
        st.divider()
        _render_dataset_validation_section()

    st.caption(f"Disclaimer: {report.disclaimer}")


def _list_dataset_sample_clips() -> list[tuple[str, str, Path]]:
    """Return available downloaded public dataset clips as (label, task_name, path)."""
    base = project_root() / "data" / "datasets"
    groups: tuple[tuple[str, str, str, str], ...] = (
        ("[Stimming Pos] AV-ASD", "stimming", "av_asd_clips/stimming", "*.mp4"),
        ("[Stimming Pos] SSBD+", "stimming", "ssbd_plus_clips/armflapping", "*.mp4"),
        ("[Stimming Pos] StimASD Arm-Flapping", "stimming", "stimasd/armflapping", "*.mp4"),
        ("[Stimming Pos] StimASD Head-Banging", "stimming", "stimasd/headbanging", "*.mp4"),
        ("[Stimming Pos] StimASD Rocking", "stimming", "stimasd/rocking", "*.mp4"),
        ("[Control Bg] AV-ASD (Video -> Stimming)", "stimming", "av_asd_clips/background", "*.mp4"),
        ("[Motor Gait] StimASD Toe-Walking (-> Balance)", "balance", "stimasd/toewalking", "*.mp4"),
        ("[Control Bg] AV-ASD (Video -> Balance)", "balance", "av_asd_clips/background", "*.mp4"),
        ("[Eye Avoidance] AV-ASD", "gaze", "av_asd_clips/eye_contact_avoidance", "*.mp4"),
        ("[Control Bg] AV-ASD (Video -> Gaze)", "gaze", "av_asd_clips/background", "*.mp4"),
        ("[Verbal Non-Resp] AV-ASD (.wav)", "audio", "av_asd_clips/verbal_non_responsive", "*.wav"),
        ("[Control Bg] AV-ASD (.wav)", "audio", "av_asd_clips/background", "*.wav"),
    )
    items: list[tuple[str, str, Path]] = []
    for prefix, task_name, rel_dir, pattern in groups:
        folder = base / rel_dir
        if not folder.is_dir():
            continue
        for clip in sorted(folder.glob(pattern)):
            items.append((f"{prefix}: {clip.name}", task_name, clip))
    return items


def _refresh_fused_report(
    cfg: AppConfig,
    tasks_state: dict[str, TaskResult],
    *,
    child_id: str,
    age_years: int,
    custom_name: str,
    source_mode: str,
) -> None:
    st.session_state["latest_report"] = fuse_session(
        tasks_state,
        cfg.fusion,
        child_id=child_id,
        age_years=age_years,
        source_mode=source_mode,
        session_id=custom_name.strip() or None,
        disclaimer=cfg.disclaimer,
    )


def _run_audio_with_live_indicator(
    cfg: AppConfig,
    *,
    duration_s: float,
    status_slot: object,
    meter_slot: object,
    speedometer_slot: object,
    preview_slot: object | None = None,
    cam_service: LiveCameraService | None = None,
) -> TaskResult:
    """Capture 3-chime audio with real-time mic bar, moving risk speedometer, and live video."""
    task_cfg = cfg.tasks["audio"]
    noise_thresh = float(task_cfg.get("min_noise_floor_rms", 0.005)) * 2.5
    raw_cues = [float(x) for x in task_cfg.get("multi_cue_times_s", [1.0, 5.5, 10.0])]
    active_cues = [t for t in raw_cues if 0.0 <= t < max(duration_s - 1.0, 0.5)]
    if not active_cues:
        active_cues = [min(1.0, max(0.2, duration_s * 0.15))]
    total_cues = len(active_cues)
    last_cam_seq = -1
    last_speedo_push = -1.0
    prev_speedo = 0.0
    cue_responded: dict[int, float] = {}

    def _on_audio_level(elapsed_s: float, rms: float, cue_played: bool) -> None:
        nonlocal last_cam_seq, last_speedo_push, prev_speedo
        level_norm = min(1.0, max(0.0, rms * 14.0))
        cues_done = sum(1 for t_c in active_cues if elapsed_s >= t_c)
        meter_slot.progress(
            level_norm,
            text=f"Mic Level ({elapsed_s:.1f}s / {duration_s:.0f}s | Chime {cues_done}/{total_cues})",
        )
        if not cue_played:
            banner = f"AUDIO BASELINE (CHIME 1/{total_cues} AT {active_cues[0]:.1f}s)"
            banner_color = (235, 200, 70)
            status_slot.caption(f"Measuring quiet room baseline... Chime 1/{total_cues} next.")
            live_risk = 0.0
        else:
            cue_idx = max(0, cues_done - 1)
            since_cue = max(0.0, elapsed_s - active_cues[cue_idx])
            if rms > noise_thresh and since_cue > 0.15 and cue_idx not in cue_responded:
                cue_responded[cue_idx] = since_cue
            if cue_idx in cue_responded:
                rt_s = cue_responded[cue_idx]
                banner = f"CHIME {cues_done}/{total_cues}: VOICE DETECTED ({rt_s:.2f}s)"
                banner_color = (70, 220, 120)
                status_slot.caption(f"Chime {cues_done}/{total_cues}: Voice detected in {rt_s:.2f}s.")
                live_risk = min(85.0, max(6.0, (rt_s / 3.5) * 75.0))
            else:
                banner = f"CHIME {cues_done}/{total_cues} PLAYED - LISTENING"
                banner_color = (0, 210, 255)
                status_slot.caption(f"Chime {cues_done}/{total_cues} played. Listening for vocal response...")
                live_risk = min(90.0, (since_cue / 3.5) * 85.0)

        if (elapsed_s - last_speedo_push) >= 0.35:
            last_speedo_push = elapsed_s
            live_band = risk_band_for_score(
                live_risk, low_max=cfg.fusion.low_max, medium_max=cfg.fusion.medium_max
            )
            speedometer_slot.markdown(
                render_animated_speedometer_html(
                    live_risk,
                    live_band,
                    prev_score=prev_speedo,
                    low_max=cfg.fusion.low_max,
                    medium_max=cfg.fusion.medium_max,
                    title="Live Audio Response Monitor",
                    subtitle=f"Chime {cues_done}/{total_cues} | Recording {elapsed_s:.1f}s / {duration_s:.0f}s",
                    mode_badge="LIVE AUDIO",
                    compact=True,
                    spring_easing=False,
                    duration_s=0.35,
                    anim_salt=f"aud_{elapsed_s:.2f}",
                ),
                unsafe_allow_html=True,
            )
            prev_speedo = live_risk

        if preview_slot is not None and cam_service is not None and cam_service.is_running:
            got = cam_service.get_latest_frame(after_seq=last_cam_seq, timeout_s=0.0)
            if got is not None:
                last_cam_seq, frame_bgr = got
                annotated = draw_header_banner(
                    frame_bgr.copy(), banner, banner_color, elapsed_s, duration_s
                )
                preview_slot.image(_encode_preview_jpeg(annotated), output_format="JPEG", use_container_width=True)

    res = run_audio_station(
        cfg,
        record_duration_s=duration_s,
        cue_times_s=active_cues,
        level_callback=_on_audio_level,
    )
    meter_slot.empty()
    return res


def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "task_results": {},
        "latest_report": None,
        "active_step": "gaze",
        "trial_buffer": None,
        "gaze_calib": CalibrationProfile(),
        "gaze_calib_samples": {"center": [], "left": [], "right": []},
        "gaze_calib_verified": {"center": False, "left": False, "right": False},
        "gaze_calib_yaws": {"center": 0.0, "left": None, "right": None},
        "gaze_calib_feedback": "",
        "gaze_allow_uncalib": False,
        "last_speedo_score": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_session() -> None:
    st.session_state["task_results"] = {}
    st.session_state["latest_report"] = None
    st.session_state["trial_buffer"] = None
    st.session_state["active_step"] = "gaze"
    st.session_state["gaze_calib"] = CalibrationProfile()
    st.session_state["gaze_calib_samples"] = {"center": [], "left": [], "right": []}
    st.session_state["gaze_calib_verified"] = {"center": False, "left": False, "right": False}
    st.session_state["gaze_calib_yaws"] = {"center": 0.0, "left": None, "right": None}
    st.session_state["gaze_calib_feedback"] = ""
    st.session_state["gaze_allow_uncalib"] = False
    st.session_state["last_speedo_score"] = 0.0


def main() -> None:
    st.set_page_config(page_title="SenseGuard Screening Dashboard", layout="wide")
    _inject_dashboard_css()
    _init_session_state()

    cfg = load_config()
    cam_service = _get_camera_service()
    model_runner = _get_model_runner()
    stimulus_ctrl = _get_stimulus_controller(cfg.hardware.hdmi_display)

    st.markdown(
        "<div class='sg-header'>"
        "<h1>SenseGuard: Early Behavioral Screening Aid</h1>"
        "<p>4-Station Contactless Screening (Ages 2-5) | Low: 0-33% | Medium: 34-66% | High: 67-100% | Screening aid only, not a diagnosis.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    tasks_state: dict[str, TaskResult] = st.session_state["task_results"]
    active_step: StepKey = st.session_state["active_step"]

    # --- CLEAN CUSTOMER-FIRST SIDEBAR ---
    with st.sidebar:
        st.header("Child Profile")
        child_id = st.text_input("Child Name / ID", value="CHILD-001")
        age_years = int(
            st.number_input(
                f"Age ({TARGET_AGE_MIN_YEARS}-{TARGET_AGE_MAX_YEARS} years)",
                min_value=TARGET_AGE_MIN_YEARS,
                max_value=TARGET_AGE_MAX_YEARS,
                value=4,
                step=1,
            )
        )

        st.divider()
        st.markdown("**Screening Progress**")
        done_count = 0
        for t in TASK_NAMES:
            res = tasks_state.get(t)
            if res is not None and res.completed and res.risk_score is not None:
                done_count += 1
                st.caption(f"✓ {TASK_LABELS[t]}: **{res.risk_score:.1f}%**")
            else:
                st.caption(f"○ {TASK_LABELS[t]}: Pending")
        st.progress(done_count / 4.0, text=f"{done_count} / 4 stations completed")

        if st.button("Start New Session", use_container_width=True):
            stimulus_ctrl.stop()
            _reset_session()
            st.rerun()

        st.divider()
        with st.expander("Hardware & Advanced Options", expanded=False):
            input_mode = st.radio(
                "Input Source",
                options=["Live Camera & Mic", "Replay Recorded Files"],
                index=0,
            )
            trial_dur = int(
                st.slider("Station Test Duration (sec)", min_value=5, max_value=60, value=15)
            )
            custom_file_name = st.text_input(
                "Custom Save File Name",
                value="",
                placeholder="Auto-generated if blank",
            )
            if input_mode == "Live Camera & Mic":
                live_camera_on = st.toggle("Keep Live Camera ON", value=True)
                auto_hdmi_stim = st.toggle(
                    "Auto-play HDMI Stimulus (Step 1)",
                    value=(HDMIStimulusController.detect_player() is not None),
                )
                cam_override = st.selectbox("Webcam Device", options=["Auto", 0, 1, 2], index=0)
                if cam_override == "Auto":
                    if active_step == "balance":
                        selected_cam = cfg.hardware.balance_camera_index
                    elif active_step == "stimming":
                        selected_cam = cfg.hardware.stimming_camera_index
                    else:
                        selected_cam = cfg.hardware.gaze_camera_index
                else:
                    selected_cam = int(cam_override)
            else:
                live_camera_on = False
                auto_hdmi_stim = False
                selected_cam = 0

        with st.expander("Load Saved Session", expanded=False):
            sessions_dir = project_root() / "data" / "sessions"
            saved_files = sorted(sessions_dir.glob("*.json"), reverse=True) if sessions_dir.exists() else []
            if saved_files:
                selected = st.selectbox(
                    "Choose Record", options=saved_files, format_func=lambda p: p.name
                )
                if st.button("Open Saved Report", use_container_width=True):
                    loaded = SessionReport.load_json(selected)
                    st.session_state["task_results"] = dict(loaded.tasks)
                    st.session_state["latest_report"] = loaded
                    st.session_state["active_step"] = "report"
                    st.rerun()
            else:
                st.caption("No saved session records yet.")

    source_mode = "replay" if input_mode != "Live Camera & Mic" else "live"

    # --- OFFLINE REPLAY MODE (Tucked cleanly under Hardware & Advanced Options) ---
    if input_mode != "Live Camera & Mic":
        cam_service.stop()
        model_runner.close()
        stimulus_ctrl.stop()
        st.session_state["trial_buffer"] = None

        st.subheader("Offline File Replay Mode")
        st.caption("Upload recorded station videos/audio or run downloaded public benchmark clips.")
        show_replay_preview = st.checkbox("Show video preview while analyzing", value=True)
        c1, c2, c3, c4 = st.columns(4)
        replay_status_slot = st.empty()
        replay_preview_slot = st.empty()
        replay_cb = (
            _make_replay_preview_callback(replay_preview_slot, replay_status_slot)
            if show_replay_preview
            else None
        )

        with c1:
            gaze_file = st.file_uploader("1A. Gaze Video", type=["mp4", "avi", "mov", "gif"], key="up_gaze")
            if st.button("Analyze Gaze", disabled=gaze_file is None, use_container_width=True):
                tmp = _save_uploaded_temp(gaze_file)
                try:
                    tasks_state["gaze"] = run_gaze_station(cfg, video_source=tmp, frame_callback=replay_cb)
                    _refresh_fused_report(cfg, tasks_state, child_id=child_id, age_years=age_years, custom_name=custom_file_name, source_mode=source_mode)
                    replay_status_slot.success("Gaze analysis complete.")
                finally:
                    tmp.unlink(missing_ok=True)
        with c2:
            stim_file = st.file_uploader("1B. Movement Video", type=["mp4", "avi", "mov", "gif"], key="up_stim")
            if st.button("Analyze Movement", disabled=stim_file is None, use_container_width=True):
                tmp = _save_uploaded_temp(stim_file)
                try:
                    tasks_state["stimming"] = run_stimming_station(cfg, video_source=tmp, frame_callback=replay_cb)
                    _refresh_fused_report(cfg, tasks_state, child_id=child_id, age_years=age_years, custom_name=custom_file_name, source_mode=source_mode)
                    replay_status_slot.success("Movement analysis complete.")
                finally:
                    tmp.unlink(missing_ok=True)
        with c3:
            audio_file = st.file_uploader("2. Child Audio (.wav)", type=["wav"], key="up_audio")
            onset_ms = st.number_input("Cue Onset (ms, 0=none)", min_value=0.0, max_value=60000.0, value=0.0)
            if st.button("Analyze Audio", disabled=audio_file is None, use_container_width=True):
                tmp = _save_uploaded_temp(audio_file)
                try:
                    tasks_state["audio"] = run_audio_station(cfg, wav_source=tmp, stimulus_onset_ms=onset_ms if onset_ms > 0 else None)
                    _refresh_fused_report(cfg, tasks_state, child_id=child_id, age_years=age_years, custom_name=custom_file_name, source_mode=source_mode)
                    replay_status_slot.success("Audio analysis complete.")
                finally:
                    tmp.unlink(missing_ok=True)
        with c4:
            bal_file = st.file_uploader("3. Balance Video", type=["mp4", "avi", "mov", "gif"], key="up_bal")
            if st.button("Analyze Balance", disabled=bal_file is None, use_container_width=True):
                tmp = _save_uploaded_temp(bal_file)
                try:
                    tasks_state["balance"] = run_balance_station(cfg, video_source=tmp, frame_callback=replay_cb)
                    _refresh_fused_report(cfg, tasks_state, child_id=child_id, age_years=age_years, custom_name=custom_file_name, source_mode=source_mode)
                    replay_status_slot.success("Balance analysis complete.")
                finally:
                    tmp.unlink(missing_ok=True)

        dataset_samples = _list_dataset_sample_clips()
        if dataset_samples:
            with st.expander("Quick-Test Downloaded Dataset Clip (AV-ASD / SSBD+ / StimASD)", expanded=False):
                sample_idx = st.selectbox(
                    "Dataset Clip",
                    options=list(range(len(dataset_samples))),
                    format_func=lambda idx: dataset_samples[idx][0],
                    key="ds_sample_idx",
                )
                sample_label, sample_task, sample_path = dataset_samples[int(sample_idx)]
                if st.button(f"Run {TASK_LABELS[sample_task]} on Selected Clip", key="btn_run_ds_sample"):
                    if sample_task == "gaze":
                        tasks_state["gaze"] = run_gaze_station(cfg, video_source=sample_path, frame_callback=replay_cb)
                    elif sample_task == "stimming":
                        tasks_state["stimming"] = run_stimming_station(cfg, video_source=sample_path, frame_callback=replay_cb)
                    elif sample_task == "balance":
                        tasks_state["balance"] = run_balance_station(cfg, video_source=sample_path, frame_callback=replay_cb)
                    elif sample_task == "audio":
                        tasks_state["audio"] = run_audio_station(cfg, wav_source=sample_path)
                    _refresh_fused_report(cfg, tasks_state, child_id=child_id, age_years=age_years, custom_name=custom_file_name, source_mode=source_mode)
                    replay_status_slot.success(f"Completed: {sample_label}")

        st.divider()
        _render_report_page(
            cfg,
            tasks_state,
            child_id=child_id,
            age_years=age_years,
            custom_file_name=custom_file_name,
            source_mode=source_mode,
        )
        return

    # --- GUIDED 5-STEP TOP PROGRESS STEPPER ---
    step_cols = st.columns(5, gap="small")
    active_instruction = ""
    for col, (step_key, step_label, step_hint) in zip(step_cols, STEP_DEFS, strict=True):
        is_current = active_step == step_key
        if is_current:
            active_instruction = step_hint
        badge = ""
        if step_key != "report" and step_key in tasks_state:
            res = tasks_state[step_key]
            badge = (
                f" ✓ ({res.risk_score:.0f}%)"
                if res.completed and res.risk_score is not None
                else " (!)"
            )
        elif step_key == "report":
            badge = f" ({done_count}/4)"
        with col:
            if st.button(
                f"{step_label}{badge}",
                key=f"step_nav_{step_key}",
                type="primary" if is_current else "secondary",
                use_container_width=True,
            ):
                stimulus_ctrl.stop()
                st.session_state["active_step"] = step_key
                st.session_state["trial_buffer"] = None
                st.rerun()

    st.markdown(
        f"<div class='sg-instruction-bar'>{html.escape(active_instruction)}</div>",
        unsafe_allow_html=True,
    )

    # --- STEP 5: DEDICATED FINAL REPORT & PRINT PAGE ---
    if active_step == "report":
        cam_service.stop()
        model_runner.close()
        stimulus_ctrl.stop()
        _render_report_page(
            cfg,
            tasks_state,
            child_id=child_id,
            age_years=age_years,
            custom_file_name=custom_file_name,
            source_mode=source_mode,
        )
        return

    # --- STEPS 1-4: CENTERED 3-COLUMN LIVE SCREENING WORKSPACE ---
    active_mode: LiveMode = active_step
    if not live_camera_on:
        cam_service.stop()
        model_runner.close()
        stimulus_ctrl.stop()

    gaze_calib: CalibrationProfile = st.session_state["gaze_calib"]
    cal_verified: dict[str, bool] = st.session_state["gaze_calib_verified"]
    cal_yaws: dict[str, float | None] = st.session_state["gaze_calib_yaws"]
    gaze_target_deg = float(gaze_calib.target_yaw_deg)
    calib_prompt_hud: str | None = None
    calib_target_hud: float | None = None

    if active_mode == "gaze":
        if not cal_verified["center"]:
            calib_prompt_hud = "STEP 1/3: LOOK CENTER (0 deg)"
            calib_target_hud = 0.0
        elif not cal_verified["left"]:
            calib_prompt_hud = f"STEP 2/3: TURN HEAD LEFT (-{int(gaze_target_deg)} deg)"
            calib_target_hud = -gaze_target_deg
        elif not cal_verified["right"]:
            calib_prompt_hud = f"STEP 3/3: TURN HEAD RIGHT (+{int(gaze_target_deg)} deg)"
            calib_target_hud = gaze_target_deg

    trial_buffer: LiveTrialBuffer | None = st.session_state.get("trial_buffer")
    audio_trigger_clicked = False

    left_col, center_col, right_col = st.columns([1.0, 2.1, 1.0], gap="medium")

    with left_col:
        st.markdown("<div class='sg-col-title'>Visual Stations (%)</div>", unsafe_allow_html=True)
        gaze_card_slot = st.empty()
        stim_card_slot = st.empty()
        gaze_card_slot.markdown(
            _station_side_card_html(
                "gaze",
                tasks_state.get("gaze"),
                weight_pct=TASK_WEIGHTS_PCT["gaze"],
                low_max=cfg.fusion.low_max,
                medium_max=cfg.fusion.medium_max,
                is_active=(active_mode == "gaze"),
            ),
            unsafe_allow_html=True,
        )
        stim_card_slot.markdown(
            _station_side_card_html(
                "stimming",
                tasks_state.get("stimming"),
                weight_pct=TASK_WEIGHTS_PCT["stimming"],
                low_max=cfg.fusion.low_max,
                medium_max=cfg.fusion.medium_max,
                is_active=(active_mode == "stimming"),
            ),
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown("<div class='sg-col-title'>Audio & Motor Stations (%)</div>", unsafe_allow_html=True)
        audio_card_slot = st.empty()
        balance_card_slot = st.empty()
        audio_card_slot.markdown(
            _station_side_card_html(
                "audio",
                tasks_state.get("audio"),
                weight_pct=TASK_WEIGHTS_PCT["audio"],
                low_max=cfg.fusion.low_max,
                medium_max=cfg.fusion.medium_max,
                is_active=(active_mode == "audio"),
            ),
            unsafe_allow_html=True,
        )
        balance_card_slot.markdown(
            _station_side_card_html(
                "balance",
                tasks_state.get("balance"),
                weight_pct=TASK_WEIGHTS_PCT["balance"],
                low_max=cfg.fusion.low_max,
                medium_max=cfg.fusion.medium_max,
                is_active=(active_mode == "balance"),
            ),
            unsafe_allow_html=True,
        )

    with center_col:
        # Compact inline 1-row Eye-Gaze Degree Calibration bar (never pushes camera off-screen!)
        if active_mode == "gaze":
            cal_samples: dict[str, list[GazeFrameObservation]] = st.session_state["gaze_calib_samples"]
            prompts_dir = project_root() / "data" / "prompts"
            needs_cal = (not gaze_calib.degree_verified) and (not bool(st.session_state["gaze_allow_uncalib"]))

            if needs_cal:
                c_b1, c_b2, c_b3, c_opt = st.columns([1.0, 1.0, 1.0, 0.72], gap="small")
                step_defs = (
                    (c_b1, "center", "1. Center (0°)"),
                    (c_b2, "left", f"2. Left (-{int(gaze_target_deg)}°)"),
                    (c_b3, "right", f"3. Right (+{int(gaze_target_deg)}°)"),
                )
                for col_c, pt_name, btn_lbl in step_defs:
                    with col_c:
                        ok_mark = " ✓" if cal_verified[pt_name] else ""
                        disabled_step = (not live_camera_on) or (
                            pt_name in ("left", "right") and not cal_verified["center"]
                        )
                        is_next = (not cal_verified[pt_name]) and (not disabled_step) and (
                            pt_name == "center"
                            or (pt_name == "left" and cal_verified["center"])
                            or (pt_name == "right" and cal_verified["center"] and cal_verified["left"])
                        )
                        if st.button(
                            f"{btn_lbl}{ok_mark}",
                            key=f"btn_cal_{pt_name}",
                            disabled=disabled_step,
                            type="primary" if is_next else "secondary",
                            use_container_width=True,
                        ):
                            stimulus_ctrl.show_calibration_point(pt_name, prompts_dir)
                            cam_service.ensure_running(
                                selected_cam,
                                width=cfg.hardware.frame_width,
                                height=cfg.hardware.frame_height,
                                target_fps=cfg.hardware.target_fps,
                                fourcc=cfg.hardware.fourcc,
                            )
                            captured = _capture_calibration_observations(
                                cam_service, model_runner, cfg, duration_s=1.5
                            )
                            stimulus_ctrl.stop()
                            other_yaw = (
                                cal_yaws["right"]
                                if pt_name == "left"
                                else (cal_yaws["left"] if pt_name == "right" else None)
                            )
                            ok_step, deg_meas, fb_msg = verify_calibration_step(
                                pt_name,
                                captured,
                                center_yaw_deg=float(cal_yaws["center"] or 0.0),
                                target_yaw_deg=gaze_target_deg,
                                other_side_rel_yaw_deg=other_yaw,
                            )
                            st.session_state["gaze_calib_feedback"] = ("ok" if ok_step else "err", fb_msg)
                            if ok_step:
                                cal_samples[pt_name] = captured
                                cal_verified[pt_name] = True
                                cal_yaws[pt_name] = deg_meas
                                if cal_samples["center"]:
                                    st.session_state["gaze_calib"] = calibrate_from_observations(
                                        cal_samples["center"],
                                        cal_samples["left"] if cal_verified["left"] else None,
                                        cal_samples["right"] if cal_verified["right"] else None,
                                        target_yaw_deg=gaze_target_deg,
                                    )
                            st.rerun()
                with c_opt:
                    with st.popover("Options", use_container_width=True):
                        new_deg = int(
                            st.slider(
                                "Target Head Angle (deg)",
                                min_value=10,
                                max_value=25,
                                value=int(round(gaze_target_deg)),
                                step=1,
                                key="gaze_target_deg_slider",
                            )
                        )
                        if float(new_deg) != float(gaze_calib.target_yaw_deg):
                            gaze_calib.target_yaw_deg = float(new_deg)
                            gaze_calib.degree_verified = False
                            st.session_state["gaze_calib_verified"]["left"] = False
                            st.session_state["gaze_calib_verified"]["right"] = False
                            st.session_state["gaze_calib_yaws"]["left"] = None
                            st.session_state["gaze_calib_yaws"]["right"] = None
                            st.rerun()
                        st.session_state["gaze_allow_uncalib"] = st.checkbox(
                            "Skip calibration (child refused)",
                            value=bool(st.session_state["gaze_allow_uncalib"]),
                            key="chk_gaze_uncalib_fallback",
                        )
                        if st.button("Reset Calibration", key="btn_cal_reset", use_container_width=True):
                            stimulus_ctrl.stop()
                            st.session_state["gaze_calib"] = CalibrationProfile(target_yaw_deg=float(new_deg))
                            st.session_state["gaze_calib_samples"] = {"center": [], "left": [], "right": []}
                            st.session_state["gaze_calib_verified"] = {"center": False, "left": False, "right": False}
                            st.session_state["gaze_calib_yaws"] = {"center": 0.0, "left": None, "right": None}
                            st.session_state["gaze_calib_feedback"] = ""
                            st.rerun()
                        st.caption("Ref: Chang et al. (2021); Krafka et al. (2016); Papoutsaki et al. (2016).")

                fb = st.session_state.get("gaze_calib_feedback")
                if isinstance(fb, tuple) and len(fb) == 2:
                    if fb[0] == "ok":
                        st.success(fb[1])
                    else:
                        st.error(fb[1])

        # Clean primary action bar directly above webcam
        gaze_blocked = (
            active_mode == "gaze"
            and not gaze_calib.degree_verified
            and not bool(st.session_state.get("gaze_allow_uncalib", False))
        )
        next_key, next_label = NEXT_STEP_MAP[active_step]
        station_done = active_mode in tasks_state and tasks_state[active_mode].completed

        act_l, act_r = st.columns([1.45, 1.0], gap="small")
        with act_l:
            if active_mode == "audio":
                audio_dur_preview = float(min(trial_dur, 20))
                raw_cues = [float(x) for x in cfg.tasks["audio"].get("multi_cue_times_s", [1.0, 5.5, 10.0])]
                n_cues_preview = max(1, sum(1 for t in raw_cues if 0.0 <= t < max(audio_dur_preview - 1.0, 0.5)))
                audio_trigger_clicked = st.button(
                    f"Start {n_cues_preview}-Chime Audio Test ({int(audio_dur_preview)}s)",
                    type="primary",
                    use_container_width=True,
                )
            elif trial_buffer is not None and trial_buffer.station == active_mode:
                if st.button("Stop & Score Now", type="primary", use_container_width=True):
                    stimulus_ctrl.stop()
                    res = trial_buffer.finalize(cfg, calib=gaze_calib if active_mode == "gaze" else None)
                    tasks_state[trial_buffer.station] = res
                    st.session_state["trial_buffer"] = None
                    _refresh_fused_report(
                        cfg, tasks_state, child_id=child_id, age_years=age_years, custom_name=custom_file_name, source_mode=source_mode
                    )
                    st.rerun()
            else:
                btn_text = (
                    "Complete 3-Angle Calibration Above First"
                    if gaze_blocked
                    else (
                        f"Re-Run {TASK_LABELS[active_mode]} ({trial_dur}s)"
                        if station_done
                        else f"Start {TASK_LABELS[active_mode]} ({trial_dur}s)"
                    )
                )
                if st.button(
                    btn_text,
                    type="primary" if not station_done else "secondary",
                    disabled=(not live_camera_on) or gaze_blocked,
                    use_container_width=True,
                ):
                    if active_mode == "gaze" and auto_hdmi_stim:
                        stimulus_ctrl.show_media(_resolve_gaze_stimulus_video(cfg), is_image=False)
                    st.session_state["trial_buffer"] = LiveTrialBuffer(
                        station=active_mode,
                        duration_s=float(trial_dur),
                    )
                    st.rerun()

        with act_r:
            if active_mode == "gaze" and (gaze_calib.degree_verified or st.session_state["gaze_allow_uncalib"]) and not station_done:
                cal_tag = f"Calibrated (+/-{gaze_calib.target_yaw_deg:.0f}°) ✓" if gaze_calib.degree_verified else "Uncalibrated Mode"
                with st.popover(cal_tag, use_container_width=True):
                    if st.button("Recalibrate Gaze", key="btn_recal_gaze", use_container_width=True):
                        st.session_state["gaze_calib"] = CalibrationProfile(target_yaw_deg=gaze_target_deg)
                        st.session_state["gaze_calib_samples"] = {"center": [], "left": [], "right": []}
                        st.session_state["gaze_calib_verified"] = {"center": False, "left": False, "right": False}
                        st.session_state["gaze_calib_yaws"] = {"center": 0.0, "left": None, "right": None}
                        st.session_state["gaze_allow_uncalib"] = False
                        st.session_state["gaze_calib_feedback"] = ""
                        st.rerun()
            else:
                if st.button(
                    next_label,
                    type="primary" if station_done else "secondary",
                    use_container_width=True,
                ):
                    stimulus_ctrl.stop()
                    st.session_state["active_step"] = next_key
                    st.session_state["trial_buffer"] = None
                    st.rerun()

        live_progress_slot = st.empty()
        live_audio_slot = st.empty()
        live_preview_slot = st.empty()
        live_status_slot = st.empty()
        live_speedometer_slot = st.empty()

        # Render initial Overall Risk Speedometer immediately so it is ALWAYS visible in center!
        latest_rep: SessionReport | None = st.session_state.get("latest_report")
        init_score = latest_rep.overall_risk_score if latest_rep is not None else None
        init_band = latest_rep.overall_risk_band if latest_rep is not None else "Ready"
        init_prev = float(st.session_state.get("last_speedo_score", 0.0))
        init_sub = (
            f"Overall Weighted ({latest_rep.completed_count}/4 stations)"
            if latest_rep is not None and init_score is not None
            else f"Live needle activates when camera or {TASK_LABELS[active_mode]} runs"
        )
        live_speedometer_slot.markdown(
            render_animated_speedometer_html(
                init_score,
                init_band,
                prev_score=init_prev if init_score is not None else 0.0,
                low_max=cfg.fusion.low_max,
                medium_max=cfg.fusion.medium_max,
                title="Screening Risk Speedometer",
                subtitle=init_sub,
                mode_badge="OVERALL" if init_score is not None else "READY",
                compact=True,
                spring_easing=True,
                duration_s=0.80,
                anim_salt=f"init_{active_mode}_{done_count}",
            ),
            unsafe_allow_html=True,
        )
        if init_score is not None:
            st.session_state["last_speedo_score"] = float(init_score)

    # --- ENSURE CAMERA RUNNING (IF ENABLED) ---
    cam_fallback_note = ""
    if live_camera_on:
        try:
            cam_service.ensure_running(
                selected_cam,
                width=cfg.hardware.frame_width,
                height=cfg.hardware.frame_height,
                target_fps=cfg.hardware.target_fps,
                fourcc=cfg.hardware.fourcc,
            )
        except Exception as exc:
            fallback_idx = cfg.hardware.gaze_camera_index
            if cam_override == "Auto" and selected_cam != fallback_idx:
                try:
                    cam_service.ensure_running(
                        fallback_idx,
                        width=cfg.hardware.frame_width,
                        height=cfg.hardware.frame_height,
                        target_fps=cfg.hardware.target_fps,
                        fourcc=cfg.hardware.fourcc,
                    )
                    cam_fallback_note = f" (Fallback Camera {fallback_idx})"
                    selected_cam = fallback_idx
                except Exception as exc2:
                    live_preview_slot.markdown(
                        f"<div class='sg-cam-placeholder'>Camera unavailable ({html.escape(str(exc2))}).<br>"
                        f"Check webcam connection or open <b>Hardware & Advanced Options</b> -> Replay Recorded Files.</div>",
                        unsafe_allow_html=True,
                    )
                    live_camera_on = False
            else:
                live_preview_slot.markdown(
                    f"<div class='sg-cam-placeholder'>Camera {selected_cam} unavailable ({html.escape(str(exc))}).<br>"
                    f"Connect a webcam or switch to <b>Replay Recorded Files</b> in Hardware & Advanced Options.</div>",
                    unsafe_allow_html=True,
                )
                live_camera_on = False

    # --- INTERACTIVE AUDIO CAPTURE ---
    if active_mode == "audio" and audio_trigger_clicked:
        audio_dur = float(min(trial_dur, 20))
        try:
            res = _run_audio_with_live_indicator(
                cfg,
                duration_s=audio_dur,
                status_slot=live_status_slot,
                meter_slot=live_audio_slot,
                speedometer_slot=live_speedometer_slot,
                preview_slot=live_preview_slot if live_camera_on else None,
                cam_service=cam_service if live_camera_on else None,
            )
            tasks_state["audio"] = res
            _refresh_fused_report(
                cfg,
                tasks_state,
                child_id=child_id,
                age_years=age_years,
                custom_name=custom_file_name,
                source_mode=source_mode,
            )
            st.rerun()
        except Exception as exc:
            live_status_slot.error(f"Audio capture failed: {exc}")

    if not live_camera_on:
        if active_mode != "audio":
            live_preview_slot.markdown(
                "<div class='sg-cam-placeholder'>Live Camera is OFF.<br>"
                "Enable <b>Keep Live Camera ON</b> in Hardware & Advanced Options to start video tracking.</div>",
                unsafe_allow_html=True,
            )
        return

    # --- ALWAYS-ON LIVE VIDEO + MOVING RISK SPEEDOMETER LOOP ---
    stream_start = time.monotonic()
    last_seq = -1
    last_ui_push = 0.0
    last_speedo_push = 0.0
    prev_live_speedo: float = float(st.session_state.get("last_speedo_score", 0.0))
    speedo_tick = 0

    gaze_window: deque[int] = deque(maxlen=45)
    pose_window: deque[PoseFrame] = deque(maxlen=30)
    live_pose_total = 0
    live_pose_ok = 0

    while True:
        try:
            got = cam_service.get_latest_frame(after_seq=last_seq, timeout_s=0.5)
        except Exception as exc:
            live_status_slot.error(str(exc))
            break

        if got is None:
            continue

        seq, frame_bgr = got
        last_seq = seq
        active_trial: LiveTrialBuffer | None = st.session_state.get("trial_buffer")

        if active_trial is not None:
            elapsed_s = active_trial.elapsed_s()
            total_s: float | None = active_trial.duration_s
        else:
            elapsed_s = time.monotonic() - stream_start
            total_s = None

        annotated_bgr, sample, status_line = model_runner.process_frame(
            active_mode,
            frame_bgr,
            cfg,
            elapsed_s=elapsed_s,
            total_s=total_s,
            calib=gaze_calib if active_mode == "gaze" else None,
            calib_prompt=calib_prompt_hud if (active_mode == "gaze" and active_trial is None) else None,
            calib_target_deg=calib_target_hud if (active_mode == "gaze" and active_trial is None) else None,
        )

        if active_mode == "gaze":
            gaze_window.append(1 if "ON-SCREEN" in status_line else 0)
        elif active_mode in ("stimming", "balance"):
            live_pose_total += 1
            if isinstance(sample, PoseFrame):
                live_pose_ok += 1
                pose_window.append(sample)

        if active_trial is not None:
            active_trial.append(sample)
            pct = min(1.0, elapsed_s / max(active_trial.duration_s, 1e-6))
            if (time.monotonic() - last_ui_push) >= 0.05:
                live_progress_slot.progress(
                    pct,
                    text=f"Recording {TASK_LABELS[active_trial.station]}: {elapsed_s:.1f}s / {active_trial.duration_s:.0f}s",
                )
            if elapsed_s >= active_trial.duration_s:
                stimulus_ctrl.stop()
                tasks_state[active_trial.station] = active_trial.finalize(
                    cfg,
                    calib=gaze_calib if active_trial.station == "gaze" else None,
                )
                st.session_state["trial_buffer"] = None
                _refresh_fused_report(
                    cfg,
                    tasks_state,
                    child_id=child_id,
                    age_years=age_years,
                    custom_name=custom_file_name,
                    source_mode=source_mode,
                )
                st.rerun()

        now = time.monotonic()
        if (now - last_ui_push) >= 0.05:
            last_ui_push = now
            live_preview_slot.image(
                _encode_preview_jpeg(annotated_bgr),
                output_format="JPEG",
                use_container_width=True,
            )
            live_status_slot.caption(f"{status_line}{cam_fallback_note}")

        # Smoothly sweep the live speedometer arrow every ~0.38s (zero flicker, visibly responsive)
        if active_mode in ("gaze", "stimming", "balance") and (now - last_speedo_push) >= 0.38:
            live_risk = _estimate_live_station_risk(active_mode, gaze_window, pose_window)
            if live_risk is not None and (speedo_tick == 0 or abs(live_risk - prev_live_speedo) >= 1.5):
                last_speedo_push = now
                speedo_tick += 1
                live_band = risk_band_for_score(
                    live_risk, low_max=cfg.fusion.low_max, medium_max=cfg.fusion.medium_max
                )
                badge_txt = "RECORDING LIVE" if active_trial is not None else "LIVE TRACKER"
                sub_txt = (
                    f"{TASK_LABELS[active_mode]} live activity | Recording {elapsed_s:.1f}s"
                    if active_trial is not None
                    else f"{TASK_LABELS[active_mode]} instantaneous signal (press Start to score)"
                )
                live_speedometer_slot.markdown(
                    render_animated_speedometer_html(
                        live_risk,
                        live_band,
                        prev_score=prev_live_speedo,
                        low_max=cfg.fusion.low_max,
                        medium_max=cfg.fusion.medium_max,
                        title="Screening Risk Speedometer",
                        subtitle=sub_txt,
                        mode_badge=badge_txt,
                        compact=True,
                        spring_easing=False,
                        duration_s=0.38,
                        anim_salt=f"live_{speedo_tick}",
                    ),
                    unsafe_allow_html=True,
                )
                prev_live_speedo = live_risk
                st.session_state["last_speedo_score"] = float(live_risk)

                # Update active side percentage card live if not yet officially scored
                if active_mode == "gaze" and "gaze" not in tasks_state and gaze_window:
                    on_pct = 100.0 * sum(gaze_window) / len(gaze_window)
                    yaw_txt = (
                        f" | Yaw: {sample.yaw_deg - gaze_calib.yaw_offset_deg:+.1f}°"
                        if isinstance(sample, GazeFrameObservation)
                        else ""
                    )
                    gaze_card_slot.markdown(
                        _station_side_card_html(
                            "gaze",
                            None,
                            weight_pct=TASK_WEIGHTS_PCT["gaze"],
                            low_max=cfg.fusion.low_max,
                            medium_max=cfg.fusion.medium_max,
                            is_active=True,
                            live_metric_text=f"Live On-Screen: <b>{on_pct:.1f}%</b>{yaw_txt}",
                            live_score_override=live_risk,
                        ),
                        unsafe_allow_html=True,
                    )
                elif active_mode == "stimming" and "stimming" not in tasks_state and live_pose_total > 0:
                    det_pct = 100.0 * live_pose_ok / live_pose_total
                    stim_card_slot.markdown(
                        _station_side_card_html(
                            "stimming",
                            None,
                            weight_pct=TASK_WEIGHTS_PCT["stimming"],
                            low_max=cfg.fusion.low_max,
                            medium_max=cfg.fusion.medium_max,
                            is_active=True,
                            live_metric_text=f"Pose Tracked: <b>{det_pct:.1f}%</b>",
                            live_score_override=live_risk,
                        ),
                        unsafe_allow_html=True,
                    )
                elif active_mode == "balance" and "balance" not in tasks_state and live_pose_total > 0:
                    det_pct = 100.0 * live_pose_ok / live_pose_total
                    balance_card_slot.markdown(
                        _station_side_card_html(
                            "balance",
                            None,
                            weight_pct=TASK_WEIGHTS_PCT["balance"],
                            low_max=cfg.fusion.low_max,
                            medium_max=cfg.fusion.medium_max,
                            is_active=True,
                            live_metric_text=f"Body Tracked: <b>{det_pct:.1f}%</b>",
                            live_score_override=live_risk,
                        ),
                        unsafe_allow_html=True,
                    )

        time.sleep(0.005)


if __name__ == "__main__":
    main()
