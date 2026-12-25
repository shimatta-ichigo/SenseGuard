"""Thread-safe 2-page A4 vector PDF screening report generator using Matplotlib PdfPages.

Page 1 provides a plain-English summary for parents and preschool teachers.
Page 2 provides a quantitative technical appendix for clinicians and evaluation panels.
Formatted strictly for clean black-and-white or restrained 2-tone printing: white
background, 1-inch margins, serif typography, plain booktabs horizontal rules, and no
shaded banners or decorative boxes.
"""

from __future__ import annotations

import io
import textwrap
from typing import Any

from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from senseguard.fusion.taxonomy import STATION_CITATIONS, classify_station_result
from senseguard.schemas import TASK_NAMES, SessionReport, TaskResult, risk_band_for_score

STATION_TITLES: dict[str, str] = {
    "gaze": "Station 1A: Eye Gaze Tracking",
    "stimming": "Station 1B: Repetitive Motion (Stimming)",
    "audio": "Station 2: Auditory Response & Speech",
    "balance": "Station 3: Postural Balance & Gait",
}

STATION_SHORT: dict[str, str] = {
    "gaze": "1A. Eye Gaze",
    "stimming": "1B. Stimming",
    "audio": "2. Audio/Speech",
    "balance": "3. Balance/Gait",
}

DEFAULT_CONFIG_WEIGHTS: dict[str, float] = {
    "gaze": 0.30,
    "stimming": 0.30,
    "audio": 0.25,
    "balance": 0.15,
}

# A4 portrait in inches (210 x 297 mm) with 1-inch margins
A4_WIDTH_IN = 8.27
A4_HEIGHT_IN = 11.69
MARGIN_X = 1.0 / A4_WIDTH_IN  # ~0.121
RIGHT_X = 1.0 - MARGIN_X  # ~0.879
CONTENT_W = RIGHT_X - MARGIN_X
def _resolve_serif_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Times New Roman", "DejaVu Serif", "Liberation Serif"):
        if candidate in installed:
            return candidate
    return "serif"


SERIF_FONT = _resolve_serif_font()
ACCENT_SLATE = "#1F4E79"


def _fmt_num(val: Any, suffix: str = "", digits: int = 1) -> str:
    if val is None or val == "":
        return "N/A"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        return f"{float(val):.{digits}f}{suffix}"
    return str(val)


def _overall_guidance(band: str, completed_count: int) -> str:
    if completed_count == 0 or band == "Incomplete":
        return (
            "No screening stations completed successfully. Repeat capture under quiet, "
            "well-lit conditions before interpreting any behavioral indicators."
        )
    if band == "Low Risk":
        base = (
            "Observed behaviors during this brief screening session fell within typical "
            "early-childhood ranges. Continue routine developmental monitoring."
        )
    elif band == "Medium Risk":
        base = (
            "Moderate behavioral indicators were observed on one or more stations. "
            "Consider repeating the session on a calm day and sharing observations with "
            "the child's pediatrician or preschool educator."
        )
    else:
        base = (
            "Elevated behavioral indicators were observed across the screening tasks. "
            "A formal developmental evaluation by a qualified pediatrician, child "
            "psychologist, or speech-language specialist is recommended."
        )
    if completed_count < len(TASK_NAMES):
        base += f" Note: only {completed_count} of 4 stations completed; interpret with caution."
    return base


def _plain_station_summary(
    task_name: str,
    res: TaskResult | None,
    low_max: float,
    medium_max: float,
) -> str:
    if res is None:
        return "Station not executed in this session."
    if not res.completed or res.risk_score is None:
        reason = res.error_reason or "insufficient valid sensor frames"
        return f"Incomplete ({reason}). Excluded from fused score."

    m = res.metrics
    cls = classify_station_result(task_name, res, low_max=low_max, medium_max=medium_max)
    band = cls.risk_band
    sub = cls.behavior_class
    if task_name == "gaze":
        on_pct = (
            _fmt_num(float(m["social_gaze_ratio"]) * 100.0, "%", 0)
            if "social_gaze_ratio" in m
            else "N/A"
        )
        aversions = m.get("aversion_count", "N/A")
        return (
            f"{band} ({sub}). Looked at screen {on_pct} of tracked frames "
            f"with {aversions} aversion event(s)."
        )
    if task_name == "stimming":
        ep = m.get("episode_count", 0)
        freq = _fmt_num(m.get("dominant_freq_hz"), " Hz", 2)
        return (
            f"{band} ({sub}). Detected {ep} rhythmic episode(s) "
            f"(dominant oscillation {freq})."
        )
    if task_name == "audio":
        if "cue_count" in m and int(m["cue_count"]) > 1:
            rc = m.get("responded_count", 0)
            cc = m.get("cue_count", 0)
            lat = _fmt_num(m.get("response_latency_ms"), " ms", 0)
            iqr = _fmt_num(m.get("f0_iqr_hz"), " Hz", 1)
            return (
                f"{band} ({sub}). Responded to {rc}/{cc} chimes (median {lat}); "
                f"pitch spread {iqr}."
            )
        if "responded" in m:
            resp_txt = "Responded" if m["responded"] else "No response"
            lat = _fmt_num(m.get("response_latency_ms"), " ms", 0)
            iqr = _fmt_num(m.get("f0_iqr_hz"), " Hz", 1)
            return f"{band} ({sub}). {resp_txt} (delay {lat}); pitch spread {iqr}."
        iqr = _fmt_num(m.get("f0_iqr_hz"), " Hz", 1)
        return f"{band} ({sub}). Speech replay analyzed; pitch spread {iqr}."
    if task_name == "balance":
        steps = m.get("step_off_count", 0)
        sway = _fmt_num(m.get("sway_std_norm"), "", 3)
        elbow = _fmt_num(m.get("elbow_angle_mean_deg"), " deg", 0)
        dual_note = ""
        if m.get("dual_camera_active") and "cam1_risk_score" in m and "cam2_risk_score" in m:
            dual_note = (
                f" Dual-view fusion: Cam 1 {_fmt_num(m.get('cam1_risk_score'), '%', 1)} + "
                f"Cam 2 {_fmt_num(m.get('cam2_risk_score'), '%', 1)}."
            )
        return (
            f"{band} ({sub}). {steps} step-off(s), sway index {sway}, "
            f"mean elbow posture {elbow}.{dual_note}"
        )
    return f"{band} ({sub}, {res.risk_score:.1f}/100)."


def _technical_metric_lines(task_name: str, res: TaskResult | None) -> list[str]:
    if res is None:
        return ["Status: Not executed."]
    if not res.completed or res.risk_score is None:
        return [f"Status: Incomplete ({res.error_reason or 'no detail'})."]
    m = res.metrics
    if task_name == "gaze":
        sgr = float(m.get("social_gaze_ratio", 0.0))
        cal_pts = int(m.get("calib_points", 3) or 3)
        cal_rms = m.get("calib_rms_deg")
        cal_err = m.get("calib_reproj_err_pct")
        cal_ex = m.get("calib_err_x_pct")
        cal_ey = m.get("calib_err_y_pct")
        if m.get("calib_model") == "affine_2d" and cal_ex is not None and cal_ey is not None:
            cal_desc = f"5-pt 2D Affine (X {float(cal_ex):.1f}% / Y {float(cal_ey):.1f}%)"
        elif m.get("calib_model") == "affine_x_pitch_y" and cal_ex is not None:
            cal_desc = f"5-pt Affine X (Err {float(cal_ex):.1f}%) + Pitch Y"
        elif m.get("calib_model") == "affine_2d" and cal_err is not None:
            cal_desc = f"5-pt 2D Affine (Err {float(cal_err):.1f}%)"
        elif m.get("vertical_verified") and cal_rms is not None:
            cal_desc = f"5-pt 2D (RMS {float(cal_rms):.1f} deg)"
        else:
            cal_desc = f"{cal_pts}-pt ({m.get('calibrated', False)})"
        return [
            f"Social gaze ratio: {_fmt_num(sgr * 100.0, '%', 1)} | "
            f"Longest fixation: {_fmt_num(m.get('longest_fixation_s'), ' s', 2)} | "
            f"Aversion count: {m.get('aversion_count', 'N/A')}",
            f"Face detection: {_fmt_num(float(m.get('detection_ratio', 0.0)) * 100.0, '%', 1)} | "
            f"Calibration: {cal_desc} | "
            f"Figshare ASD prob: {_fmt_num(m.get('figshare_asd_prob'), '', 4)}",
        ]
    if task_name == "stimming":
        return [
            f"Episodes: {m.get('episode_count', 0)} | "
            f"Stimming duration: {_fmt_num(m.get('stimming_duration_s'), ' s', 2)} | "
            f"Dominant freq: {_fmt_num(m.get('dominant_freq_hz'), ' Hz', 2)}",
            f"Max spectral-ACF: {_fmt_num(m.get('max_spectral_acf_product'), '', 3)} | "
            f"Calibrated ASD prob: {_fmt_num(m.get('stimming_calibrator_prob'), '', 4)} | "
            f"Pose ratio: {_fmt_num(float(m.get('detection_ratio', 0.0)) * 100.0, '%', 1)}",
        ]
    if task_name == "audio":
        line1 = (
            f"VAD backend: {m.get('vad_backend_used', 'N/A')} | "
            f"Voiced duration: {_fmt_num(m.get('voiced_duration_s'), ' s', 2)} | "
            f"F0 median / IQR: {_fmt_num(m.get('f0_median_hz'), ' Hz', 1)} / {_fmt_num(m.get('f0_iqr_hz'), ' Hz', 1)}"
        )
        if "cue_count" in m and int(m["cue_count"]) > 1:
            line2 = (
                f"Cues responded: {m.get('responded_count', 0)}/{m.get('cue_count', 0)} "
                f"(miss rate {_fmt_num(float(m.get('miss_rate', 0.0)) * 100.0, '%', 1)}) | "
                f"Median / IQR RT: {_fmt_num(m.get('response_latency_ms'), ' ms', 0)} / "
                f"{_fmt_num(m.get('response_latency_iqr_ms'), ' ms', 0)}"
            )
            line3 = (
                f"Trial RTs (ms): {m.get('trial_latencies_ms', 'none')} | "
                f"Latency / Prosody risk: {_fmt_num(m.get('latency_risk'), '', 1)} / "
                f"{_fmt_num(m.get('prosody_risk'), '', 1)} | "
                f"AVSRT prob: {_fmt_num(m.get('avsrt_asd_prob'), '', 4)}"
            )
            return [line1, line2, line3]
        line2 = (
            f"Responded: {m.get('responded', 'N/A')} | "
            f"RT: {_fmt_num(m.get('response_latency_ms'), ' ms', 0)} | "
            f"Latency / Prosody risk: {_fmt_num(m.get('latency_risk'), '', 1)} / "
            f"{_fmt_num(m.get('prosody_risk'), '', 1)} | "
            f"AVSRT prob: {_fmt_num(m.get('avsrt_asd_prob'), '', 4)}"
        )
        return [line1, line2]
    if task_name == "balance":
        lines = [
            f"Step-offs: {m.get('step_off_count', 0)} | "
            f"Lateral sway std: {_fmt_num(m.get('sway_std_norm'), '', 4)} | "
            f"Shoulder tilt: {_fmt_num(m.get('mean_shoulder_tilt_deg'), ' deg', 1)}",
            f"Arm posture elbow / asym: {_fmt_num(m.get('elbow_angle_mean_deg'), ' deg', 1)} / "
            f"{_fmt_num(m.get('elbow_asym_mean_deg'), ' deg', 1)} | "
            f"Dryad gait prob: {_fmt_num(m.get('dryad_gait_asd_prob'), '', 4)}",
        ]
        if m.get("dual_camera_active") and "cam1_risk_score" in m and "cam2_risk_score" in m:
            lines.append(
                f"Dual-angle Balance fusion: Cam 1 {_fmt_num(m.get('cam1_risk_score'), '%', 1)} | "
                f"Cam 2 {_fmt_num(m.get('cam2_risk_score'), '%', 1)} -> "
                f"Fused {_fmt_num(res.risk_score, '%', 1)}"
            )
        return lines
    return [f"Risk score: {res.risk_score:.1f}/100 | Confidence: {res.confidence:.2f}"]


def _draw_rule(fig: Figure, y: float, lw: float = 0.8, color: str = "#000000") -> None:
    ax_line = fig.add_axes([MARGIN_X, y - 0.002, CONTENT_W, 0.004])
    ax_line.axhline(0.5, color=color, linewidth=lw)
    ax_line.set_xlim(0.0, 1.0)
    ax_line.set_ylim(0.0, 1.0)
    ax_line.axis("off")


def _draw_footer(fig: Figure, disclaimer: str, page_num: int, total_pages: int = 2) -> None:
    _draw_rule(fig, 0.088, lw=0.6, color="#444444")
    wrapped = textwrap.fill(f"Disclaimer: {disclaimer}", width=98)
    fig.text(
        MARGIN_X,
        0.078,
        wrapped,
        fontsize=8.0,
        fontfamily=SERIF_FONT,
        color="#222222",
        va="top",
        ha="left",
    )
    fig.text(
        RIGHT_X,
        0.036,
        f"Page {page_num} of {total_pages}",
        fontsize=8.5,
        fontfamily=SERIF_FONT,
        color="#333333",
        va="bottom",
        ha="right",
    )


def _build_page_1(report: SessionReport, low_max: float, medium_max: float) -> Figure:
    fig = Figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), facecolor="white")

    # Header
    fig.text(
        MARGIN_X,
        0.922,
        "SenseGuard Early Behavioral Screening Summary",
        fontsize=15.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color="#000000",
        va="top",
    )
    fig.text(
        MARGIN_X,
        0.896,
        "Parent and Teacher Summary Report (Non-Invasive Multi-Modal Screening Aid)",
        fontsize=10.0,
        fontstyle="italic",
        fontfamily=SERIF_FONT,
        color="#333333",
        va="top",
    )
    _draw_rule(fig, 0.880, lw=1.2)

    # Metadata block
    age_str = f"{report.age_years} years" if report.age_years is not None else "Not specified"
    gender_str = report.gender or "Not specified"
    created_short = report.created_at[:19].replace("T", " ") + " UTC"
    left_meta = [
        f"Child ID: {report.child_id}",
        f"Age / Gender: {age_str}  |  {gender_str}",
        f"Input Mode: {report.source_mode.capitalize()}",
    ]
    right_meta = [
        f"Session ID: {report.session_id}",
        f"Date / Time: {created_short}",
        f"Stations Completed: {report.completed_count} / {len(TASK_NAMES)}",
    ]
    y_meta = 0.864
    for l_txt, r_txt in zip(left_meta, right_meta, strict=True):
        fig.text(MARGIN_X, y_meta, l_txt, fontsize=9.8, fontfamily=SERIF_FONT, color="#000000", va="top")
        fig.text(0.51, y_meta, r_txt, fontsize=9.8, fontfamily=SERIF_FONT, color="#000000", va="top")
        y_meta -= 0.020

    _draw_rule(fig, 0.798, lw=0.6, color="#666666")

    # Overall screening result
    score_str = (
        f"{report.overall_risk_score:.1f} / 100"
        if report.overall_risk_score is not None
        else "Incomplete"
    )
    fig.text(
        MARGIN_X,
        0.784,
        "1. Overall Weighted Screening Result",
        fontsize=11.5,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color="#000000",
        va="top",
    )
    fig.text(
        MARGIN_X,
        0.758,
        f"Composite Risk Index: {score_str}     |     Screening Band: {report.overall_risk_band}",
        fontsize=11.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color=ACCENT_SLATE,
        va="top",
    )
    fig.text(
        MARGIN_X,
        0.736,
        f"Scale Reference: 0-{int(low_max)} Low Risk   |   {int(low_max) + 1}-{int(medium_max)} Medium Risk   |   {int(medium_max) + 1}-100 High Risk",
        fontsize=8.8,
        fontfamily=SERIF_FONT,
        color="#444444",
        va="top",
    )
    guidance = textwrap.fill(_overall_guidance(report.overall_risk_band, report.completed_count), width=92)
    fig.text(
        MARGIN_X,
        0.714,
        guidance,
        fontsize=9.6,
        fontfamily=SERIF_FONT,
        color="#111111",
        va="top",
        linespacing=1.35,
    )

    # Embedded horizontal 4-station risk bar chart
    fig.text(
        MARGIN_X,
        0.646,
        "2. Station Risk Profile",
        fontsize=11.5,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color="#000000",
        va="top",
    )
    ax = fig.add_axes([MARGIN_X + 0.145, 0.480, CONTENT_W - 0.165, 0.145])
    ax.set_facecolor("white")
    labels = [STATION_SHORT[n] for n in TASK_NAMES][::-1]
    y_pos = list(range(len(TASK_NAMES)))
    scores: list[float] = []
    completed_flags: list[bool] = []
    for name in reversed(TASK_NAMES):
        res = report.tasks.get(name)
        if res is not None and res.completed and res.risk_score is not None:
            scores.append(float(res.risk_score))
            completed_flags.append(True)
        else:
            scores.append(0.0)
            completed_flags.append(False)

    bar_colors = [
        ACCENT_SLATE if ok else "#CCCCCC" for ok in completed_flags
    ]
    ax.barh(y_pos, scores, height=0.55, color=bar_colors, edgecolor="#222222", linewidth=0.6)
    ax.axvline(low_max, color="#555555", linestyle="--", linewidth=0.8)
    ax.axvline(medium_max, color="#555555", linestyle=":", linewidth=0.9)
    ax.set_xlim(0.0, 114.0)
    ax.set_xticks([0, 20, 33, 50, 66, 80, 100])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.0, fontfamily=SERIF_FONT)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Behavioral Risk Score (0-100; lower indicates more typical response)", fontsize=8.8, fontfamily=SERIF_FONT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)

    for yi, sc, ok in zip(y_pos, scores, completed_flags, strict=True):
        txt = f"{sc:.1f}" if ok else "Not completed"
        ax.text(
            sc + 2.0 if ok else 2.0,
            yi,
            txt,
            va="center",
            ha="left",
            fontsize=8.5,
            fontfamily=SERIF_FONT,
            color="#000000" if ok else "#555555",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            zorder=5,
        )
    ax.text(low_max + 0.8, 3.45, "Low/Med", fontsize=7.5, fontfamily=SERIF_FONT, color="#444444")
    ax.text(medium_max + 0.8, 3.45, "Med/High", fontsize=7.5, fontfamily=SERIF_FONT, color="#444444")

    # Plain-English station findings table (booktabs rules)
    fig.text(
        MARGIN_X,
        0.422,
        "3. Plain-Language Station Findings",
        fontsize=11.5,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color="#000000",
        va="top",
    )
    _draw_rule(fig, 0.398, lw=1.0)
    fig.text(MARGIN_X, 0.391, "Station", fontsize=9.2, fontweight="bold", fontfamily=SERIF_FONT, va="top")
    fig.text(0.315, 0.391, "Score", fontsize=9.2, fontweight="bold", fontfamily=SERIF_FONT, va="top")
    fig.text(0.395, 0.391, "Summary Observation", fontsize=9.2, fontweight="bold", fontfamily=SERIF_FONT, va="top")
    _draw_rule(fig, 0.373, lw=0.6)

    y_row = 0.365
    for name in TASK_NAMES:
        res = report.tasks.get(name)
        sc_txt = f"{res.risk_score:.1f}" if (res and res.completed and res.risk_score is not None) else "N/A"
        summary_lines = textwrap.wrap(
            _plain_station_summary(name, res, low_max, medium_max),
            width=60,
        )[:3]
        fig.text(MARGIN_X, y_row, STATION_SHORT[name], fontsize=9.0, fontweight="bold", fontfamily=SERIF_FONT, va="top")
        fig.text(0.315, y_row, sc_txt, fontsize=9.0, fontfamily=SERIF_FONT, va="top")
        fig.text(
            0.395,
            y_row,
            "\n".join(summary_lines),
            fontsize=8.8,
            fontfamily=SERIF_FONT,
            va="top",
            linespacing=1.28,
        )
        y_row -= max(0.036, 0.0165 * len(summary_lines) + 0.011)

    _draw_rule(fig, y_row + 0.005, lw=1.0)

    # Data-quality / session notices
    y_flag = y_row - 0.014
    fig.text(
        MARGIN_X,
        y_flag,
        "4. Session Quality & Follow-Up Notices",
        fontsize=11.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color="#000000",
        va="top",
    )
    y_flag -= 0.022
    if report.summary_flags:
        for flag in report.summary_flags[:5]:
            wrapped = textwrap.fill(f"- {flag}", width=94)
            fig.text(
                MARGIN_X,
                y_flag,
                wrapped,
                fontsize=8.6,
                fontfamily=SERIF_FONT,
                color="#222222",
                va="top",
                linespacing=1.22,
            )
            y_flag -= 0.0155 * (wrapped.count("\n") + 1) + 0.004
            if y_flag < 0.115:
                break
    else:
        fig.text(
            MARGIN_X,
            y_flag,
            "No data-quality warnings or elevated risk flags recorded.",
            fontsize=8.8,
            fontfamily=SERIF_FONT,
            color="#222222",
            va="top",
        )

    _draw_footer(fig, report.disclaimer, page_num=1, total_pages=2)
    return fig


def _build_page_2(report: SessionReport, low_max: float, medium_max: float) -> Figure:
    fig = Figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), facecolor="white")

    fig.text(
        MARGIN_X,
        0.922,
        "SenseGuard Technical Appendix",
        fontsize=15.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        color="#000000",
        va="top",
    )
    fig.text(
        MARGIN_X,
        0.896,
        f"Session: {report.session_id}  |  Child ID: {report.child_id}  |  Mode: {report.source_mode.capitalize()}",
        fontsize=9.0,
        fontstyle="italic",
        fontfamily=SERIF_FONT,
        color="#333333",
        va="top",
    )
    _draw_rule(fig, 0.880, lw=1.2)

    # Table 1: Decision-Level Fusion Breakdown
    fig.text(
        MARGIN_X,
        0.864,
        "1. Decision-Level Fusion Weighting and Station Execution Status",
        fontsize=11.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        va="top",
    )
    _draw_rule(fig, 0.840, lw=1.0)
    col_x = [MARGIN_X, 0.315, 0.415, 0.505, 0.595, 0.680, 0.770]
    headers = ["Station", "Cfg Wt", "Eff Wt", "Dur (s)", "Conf", "Risk", "Band"]
    for cx, h in zip(col_x, headers, strict=True):
        fig.text(cx, 0.833, h, fontsize=8.8, fontweight="bold", fontfamily=SERIF_FONT, va="top")
    _draw_rule(fig, 0.816, lw=0.6)

    y_row = 0.808
    for name in TASK_NAMES:
        res = report.tasks.get(name)
        cfg_w = DEFAULT_CONFIG_WEIGHTS.get(name, 0.0)
        eff_w = report.weights_used.get(name, 0.0)
        if res is not None and res.completed and res.risk_score is not None:
            dur_s = f"{res.duration_s:.1f}"
            conf_s = f"{res.confidence:.2f}"
            risk_s = f"{res.risk_score:.1f}"
            band_s = risk_band_for_score(res.risk_score, low_max=low_max, medium_max=medium_max)
        else:
            dur_s = f"{res.duration_s:.1f}" if res is not None else "-"
            conf_s = f"{res.confidence:.2f}" if res is not None else "-"
            risk_s = "N/A"
            band_s = "Incomplete"
        vals = [
            STATION_SHORT[name],
            f"{cfg_w:.2f}",
            f"{eff_w:.2f}",
            dur_s,
            conf_s,
            risk_s,
            band_s,
        ]
        for cx, v in zip(col_x, vals, strict=True):
            fig.text(cx, y_row, v, fontsize=8.8, fontfamily=SERIF_FONT, va="top")
        y_row -= 0.022
    _draw_rule(fig, y_row + 0.005, lw=1.0)

    fig.text(
        MARGIN_X,
        y_row - 0.008,
        r"Fusion Formula:  $R_{\mathrm{total}} = \frac{\sum_{i \in C} w_i S_i}{\sum_{i \in C} w_i}$   (computed over completed stations $C$; incomplete stations excluded).",
        fontsize=8.6,
        fontfamily=SERIF_FONT,
        color="#222222",
        va="top",
    )

    # Section 2: Detailed Per-Station Calibrated Telemetry
    y_sec = y_row - 0.058
    fig.text(
        MARGIN_X,
        y_sec,
        "2. Per-Station Extracted Features and Calibrated Model Outputs",
        fontsize=11.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        va="top",
    )
    y_sec -= 0.024
    _draw_rule(fig, y_sec + 0.004, lw=1.0)
    y_sec -= 0.008

    for name in TASK_NAMES:
        res = report.tasks.get(name)
        cls = classify_station_result(name, res, low_max=low_max, medium_max=medium_max)
        fig.text(
            MARGIN_X,
            y_sec,
            f"{STATION_TITLES[name]}  |  Class: {cls.behavior_class}",
            fontsize=9.2,
            fontweight="bold",
            fontfamily=SERIF_FONT,
            color=ACCENT_SLATE,
            va="top",
        )
        y_sec -= 0.018
        for line in _technical_metric_lines(name, res):
            wrapped = textwrap.fill(line, width=95)
            fig.text(
                MARGIN_X + 0.010,
                y_sec,
                wrapped,
                fontsize=8.3,
                fontfamily=SERIF_FONT,
                color="#111111",
                va="top",
                linespacing=1.20,
            )
            y_sec -= 0.0155 * (wrapped.count("\n") + 1) + 0.002
        cit_wrapped = textwrap.fill(f"Ref: {STATION_CITATIONS[name]['short']}", width=98)
        fig.text(
            MARGIN_X + 0.010,
            y_sec,
            cit_wrapped,
            fontsize=7.6,
            fontstyle="italic",
            fontfamily=SERIF_FONT,
            color="#444444",
            va="top",
            linespacing=1.15,
        )
        y_sec -= 0.0135 * (cit_wrapped.count("\n") + 1) + 0.008
        _draw_rule(fig, y_sec + 0.004, lw=0.4, color="#BBBBBB")

    # Section 3: Complete Flag Log
    y_sec -= 0.012
    fig.text(
        MARGIN_X,
        y_sec,
        "3. Complete Automated Audit & Quality Flag Log",
        fontsize=11.0,
        fontweight="bold",
        fontfamily=SERIF_FONT,
        va="top",
    )
    y_sec -= 0.022
    if report.summary_flags:
        for idx, flag in enumerate(report.summary_flags, start=1):
            wrapped = textwrap.fill(f"{idx}. {flag}", width=94)
            fig.text(
                MARGIN_X,
                y_sec,
                wrapped,
                fontsize=8.5,
                fontfamily=SERIF_FONT,
                color="#222222",
                va="top",
                linespacing=1.22,
            )
            y_sec -= 0.0155 * (wrapped.count("\n") + 1) + 0.004
            if y_sec < 0.115:
                break
    else:
        fig.text(
            MARGIN_X,
            y_sec,
            "No warnings or quality flags recorded for this session.",
            fontsize=8.6,
            fontfamily=SERIF_FONT,
            color="#222222",
            va="top",
        )

    _draw_footer(fig, report.disclaimer, page_num=2, total_pages=2)
    return fig


def render_session_pdf_bytes(
    report: SessionReport,
    *,
    low_max: float = 33.0,
    medium_max: float = 66.0,
) -> bytes:
    """Render a 2-page A4 vector PDF screening report and return raw PDF bytes."""
    buf = io.BytesIO()
    fig1 = _build_page_1(report, low_max=low_max, medium_max=medium_max)
    fig2 = _build_page_2(report, low_max=low_max, medium_max=medium_max)
    with PdfPages(buf) as pdf:
        pdf.savefig(fig1, dpi=150)
        pdf.savefig(fig2, dpi=150)
        info = pdf.infodict()
        info["Title"] = f"SenseGuard Screening Report - {report.session_id}"
        info["Author"] = "SenseGuard Screening Prototype"
        info["Subject"] = "Non-Invasive Early Behavioral Screening Summary"
    return buf.getvalue()
