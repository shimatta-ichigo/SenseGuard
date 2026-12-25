"""Thread-safe semi-circular Low / Medium / High risk gauge renderer."""

from __future__ import annotations

import io
import math

import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Wedge

LOW_COLOR = "#1b7f4b"
MED_COLOR = "#c97a00"
HIGH_COLOR = "#b42318"
INCOMPLETE_COLOR = "#64748b"


def _resolve_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "DejaVu Sans", "Arial", "Times New Roman"):
        if name in installed:
            return name
    return "sans-serif"


UI_FONT = _resolve_font()


def _band_hex(band: str) -> str:
    return {
        "Low Risk": LOW_COLOR,
        "Medium Risk": MED_COLOR,
        "High Risk": HIGH_COLOR,
    }.get(band, INCOMPLETE_COLOR)


def render_risk_gauge_png(
    score: float | None,
    band: str,
    *,
    low_max: float = 33.0,
    medium_max: float = 66.0,
    title: str = "Overall Weighted Screening Risk",
    subtitle: str = "",
) -> bytes:
    """Render a crisp semi-circular Low / Medium / High speedometer gauge as PNG bytes."""
    fig = Figure(figsize=(5.4, 3.15), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.88])
    ax.set_facecolor("white")
    ax.set_aspect("equal")
    ax.axis("off")

    r_outer = 1.0
    r_inner = 0.64
    width = r_outer - r_inner

    # Angles go counterclockwise from 0 deg (right = 100%) to 180 deg (left = 0%)
    ang_low_end = 180.0 * (1.0 - low_max / 100.0)
    ang_med_end = 180.0 * (1.0 - medium_max / 100.0)

    segments = [
        (ang_low_end, 180.0, LOW_COLOR, "LOW"),
        (ang_med_end, ang_low_end, MED_COLOR, "MEDIUM"),
        (0.0, ang_med_end, HIGH_COLOR, "HIGH"),
    ]
    for theta1, theta2, col, label in segments:
        ax.add_patch(
            Wedge(
                (0.0, 0.0),
                r_outer,
                theta1,
                theta2,
                width=width,
                facecolor=col,
                edgecolor="white",
                linewidth=2.2,
                alpha=0.90,
                zorder=2,
            )
        )
        mid_rad = math.radians(0.5 * (theta1 + theta2))
        lx = 0.82 * math.cos(mid_rad)
        ly = 0.82 * math.sin(mid_rad)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            fontfamily=UI_FONT,
            color="white",
            zorder=4,
        )

    # Outer percentage scale ticks (0%, 33%, 66%, 100%)
    for tick_val in (0.0, low_max, medium_max, 100.0):
        ang_rad = math.radians(180.0 * (1.0 - tick_val / 100.0))
        tx = 1.11 * math.cos(ang_rad)
        ty = 1.11 * math.sin(ang_rad)
        ha = "right" if tick_val < 10 else ("left" if tick_val > 90 else "center")
        ax.text(
            tx,
            ty,
            f"{int(round(tick_val))}%",
            ha=ha,
            va="center",
            fontsize=8.2,
            fontweight="bold",
            fontfamily=UI_FONT,
            color="#334155",
        )

    # Needle pointer
    if score is not None:
        clamped = float(np.clip(score, 0.0, 100.0))
        ang_rad = math.radians(180.0 * (1.0 - clamped / 100.0))
        tip_len = 0.77
        base_half = 0.042
        nx = tip_len * math.cos(ang_rad)
        ny = tip_len * math.sin(ang_rad)
        px = -math.sin(ang_rad) * base_half
        py = math.cos(ang_rad) * base_half
        needle = Polygon(
            [(px, py), (nx, ny), (-px, -py)],
            closed=True,
            facecolor="#0f172a",
            edgecolor="#0f172a",
            zorder=6,
        )
        ax.add_patch(needle)
    ax.add_patch(Circle((0.0, 0.0), 0.072, facecolor="#0f172a", edgecolor="white", linewidth=2.0, zorder=7))

    # Central numeric readout & risk band label
    band_col = _band_hex(band)
    score_txt = f"{score:.1f}%" if score is not None else "N/A"
    ax.text(
        0.0,
        -0.18,
        score_txt,
        ha="center",
        va="top",
        fontsize=20.0,
        fontweight="bold",
        fontfamily=UI_FONT,
        color="#0f172a",
    )
    ax.text(
        0.0,
        -0.41,
        band.upper(),
        ha="center",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        fontfamily=UI_FONT,
        color=band_col,
    )
    if subtitle:
        ax.text(
            0.0,
            -0.57,
            subtitle,
            ha="center",
            va="top",
            fontsize=7.8,
            fontfamily=UI_FONT,
            color="#475569",
        )

    ax.text(
        0.0,
        1.27,
        title,
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        fontfamily=UI_FONT,
        color="#0f172a",
    )
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-0.68, 1.38)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor="white")
    return buf.getvalue()
