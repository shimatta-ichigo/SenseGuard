"""Animated SVG Risk Speedometer with smoothly moving arrow needle."""

from __future__ import annotations

import hashlib
import html
import math

_ARC_LOW_COLOR = "#1b7f4b"
_ARC_MED_COLOR = "#d97706"
_ARC_HIGH_COLOR = "#dc2626"
_ARC_BG_COLOR = "#e2e8f0"
_NEEDLE_COLOR = "#0f172a"


def score_to_angle_deg(score: float | None) -> float:
    """Map screening risk percentage [0, 100] to speedometer needle angle [-90, +90] deg."""
    if score is None:
        return -90.0
    clamped = max(0.0, min(100.0, float(score)))
    return -90.0 + (clamped / 100.0) * 180.0


def _arc_point(cx: float, cy: float, radius: float, pct: float) -> tuple[float, float]:
    """Return SVG (x, y) coordinates on the upper semi-circle for pct in [0, 100]."""
    theta = math.pi * (1.0 - max(0.0, min(100.0, float(pct))) / 100.0)
    return (cx + radius * math.cos(theta), cy - radius * math.sin(theta))


def _arc_path(cx: float, cy: float, radius: float, pct_start: float, pct_end: float) -> str:
    """Build a clockwise SVG arc path between two percentages along the semi-circle."""
    x1, y1 = _arc_point(cx, cy, radius, pct_start)
    x2, y2 = _arc_point(cx, cy, radius, pct_end)
    return f"M {x1:.2f} {y1:.2f} A {radius:.2f} {radius:.2f} 0 0 1 {x2:.2f} {y2:.2f}"


def _band_palette(risk_band: str) -> tuple[str, str]:
    """Return (text/accent color, soft pill background) for a risk band."""
    if risk_band == "Low Risk":
        return ("#166534", "#dcfce7")
    if risk_band == "Medium Risk":
        return ("#9a3412", "#fef3c7")
    if risk_band == "High Risk":
        return ("#991b1b", "#fee2e2")
    return ("#334155", "#e2e8f0")


def render_animated_speedometer_html(
    score: float | None,
    risk_band: str,
    *,
    prev_score: float | None = None,
    low_max: float = 33.0,
    medium_max: float = 66.0,
    title: str = "Overall Screening Risk",
    subtitle: str = "",
    mode_badge: str = "OVERALL",
    compact: bool = False,
    spring_easing: bool = True,
    duration_s: float = 0.85,
    anim_salt: str = "",
) -> str:
    """Render an inline responsive SVG speedometer with an animated moving arrow needle.

    Uses GPU-composited ``transform: rotate(...)`` with ``linear()`` spring easing
    (plus a ``cubic-bezier`` fallback) inside ``@media (prefers-reduced-motion: no-preference)``.
    """
    cx, cy = 180.0, 166.0
    r_arc = 118.0
    stroke_w = 22.0

    target_deg = score_to_angle_deg(score)
    from_deg = score_to_angle_deg(prev_score if prev_score is not None else 0.0)
    if abs(target_deg - from_deg) < 0.05 and score is not None and prev_score is None:
        from_deg = -90.0

    uid_seed = f"{from_deg:.2f}|{target_deg:.2f}|{mode_badge}|{anim_salt}|{compact}"
    uid = hashlib.sha1(uid_seed.encode("utf-8")).hexdigest()[:10]

    gap = 0.7
    low_end = max(1.0, float(low_max) - gap)
    med_start = min(98.0, float(low_max) + gap)
    med_end = max(med_start + 1.0, float(medium_max) - gap)
    high_start = min(99.0, float(medium_max) + gap)

    track_d = _arc_path(cx, cy, r_arc, 0.0, 100.0)
    low_d = _arc_path(cx, cy, r_arc, 0.0, low_end)
    med_d = _arc_path(cx, cy, r_arc, med_start, med_end)
    high_d = _arc_path(cx, cy, r_arc, high_start, 100.0)

    # Graduated tick marks (minor every 5%, major every 10%) and percentage labels
    ticks_svg: list[str] = []
    for pct in range(0, 101, 5):
        is_major = (pct % 10) == 0
        r_inner = r_arc - (20.0 if is_major else 15.5)
        r_outer = r_arc - 11.5
        x1, y1 = _arc_point(cx, cy, r_inner, pct)
        x2, y2 = _arc_point(cx, cy, r_outer, pct)
        t_col = "#475569" if is_major else "#94a3b8"
        t_w = "1.8" if is_major else "1.0"
        ticks_svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{t_col}" stroke-width="{t_w}" stroke-linecap="round"/>'
        )
        if pct in (0, 20, 40, 60, 80, 100):
            lx, ly = _arc_point(cx, cy, r_arc - 31.0, pct)
            ticks_svg.append(
                f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="middle" '
                f'font-size="9.5" font-weight="600" fill="#64748b">{pct}</text>'
            )

    # Zone captions positioned along outer rim
    lx_low, ly_low = _arc_point(cx, cy, r_arc + 22.0, float(low_max) * 0.48)
    lx_med, ly_med = _arc_point(cx, cy, r_arc + 20.0, (float(low_max) + float(medium_max)) * 0.5)
    lx_high, ly_high = _arc_point(cx, cy, r_arc + 22.0, float(medium_max) + (100.0 - float(medium_max)) * 0.52)

    accent_col, pill_bg = _band_palette(risk_band)
    score_text = f"{float(score):.1f}%" if score is not None else "--%"
    aria_text = (
        f"{title}: {score_text} ({risk_band})"
        if score is not None
        else f"{title}: Ready, awaiting measurement"
    )

    if spring_easing:
        fallback_timing = "cubic-bezier(0.22, 1.25, 0.36, 1)"
        modern_timing = (
            "linear(0, 0.06 4%, 0.26 10%, 0.70 22%, 1.04 38%, "
            "1.07 47%, 1.01 61%, 0.99 75%, 1.004 88%, 1)"
        )
    else:
        fallback_timing = "cubic-bezier(0.22, 1, 0.36, 1)"
        modern_timing = "cubic-bezier(0.22, 1, 0.36, 1)"

    is_live = mode_badge.upper().startswith("LIVE")
    badge_bg = "#dbeafe" if is_live else "#f1f5f9"
    badge_fg = "#1d4ed8" if is_live else "#334155"
    max_w = "320px" if compact else "430px"
    card_pad = "10px 14px 12px 14px" if compact else "14px 18px 16px 18px"
    title_sz = "0.86rem" if compact else "0.98rem"
    score_sz = "1.55rem" if compact else "1.95rem"

    subtitle_html = (
        f'<div style="font-size:0.74rem;color:#64748b;margin-top:2px;">{html.escape(subtitle)}</div>'
        if subtitle
        else ""
    )

    return f"""
<style>
  .sg-needle-{uid} {{
    transform-origin: 0px 0px;
    transform: rotate({target_deg:.2f}deg);
    will-change: transform;
  }}
  @media (prefers-reduced-motion: no-preference) {{
    .sg-needle-{uid} {{
      animation-name: sgSweep_{uid};
      animation-duration: {max(0.15, float(duration_s)):.2f}s;
      animation-fill-mode: both;
      animation-timing-function: {fallback_timing};
      animation-timing-function: {modern_timing};
    }}
  }}
  @keyframes sgSweep_{uid} {{
    from {{ transform: rotate({from_deg:.2f}deg); }}
    to {{ transform: rotate({target_deg:.2f}deg); }}
  }}
</style>
<div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:14px;padding:{card_pad};
            box-shadow:0 2px 8px rgba(15,23,42,0.06);text-align:center;max-width:{max_w};margin:0 auto;">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:2px;">
    <span style="font-weight:700;font-size:{title_sz};color:#0f172a;text-align:left;">{html.escape(title)}</span>
    <span style="font-size:0.68rem;font-weight:700;letter-spacing:0.04em;padding:2px 8px;border-radius:999px;
                 background:{badge_bg};color:{badge_fg};white-space:nowrap;">{html.escape(mode_badge)}</span>
  </div>
  <svg viewBox="0 0 360 192" width="100%" style="display:block;max-width:{max_w};margin:0 auto;overflow:visible;"
       role="img" aria-label="{html.escape(aria_text)}">
    <path d="{track_d}" fill="none" stroke="{_ARC_BG_COLOR}" stroke-width="{stroke_w:.1f}" stroke-linecap="butt"/>
    <path d="{low_d}" fill="none" stroke="{_ARC_LOW_COLOR}" stroke-width="{stroke_w:.1f}" stroke-linecap="butt"/>
    <path d="{med_d}" fill="none" stroke="{_ARC_MED_COLOR}" stroke-width="{stroke_w:.1f}" stroke-linecap="butt"/>
    <path d="{high_d}" fill="none" stroke="{_ARC_HIGH_COLOR}" stroke-width="{stroke_w:.1f}" stroke-linecap="butt"/>
    {''.join(ticks_svg)}
    <text x="{lx_low:.1f}" y="{ly_low:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{_ARC_LOW_COLOR}">LOW</text>
    <text x="{lx_med:.1f}" y="{ly_med:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{_ARC_MED_COLOR}">MEDIUM</text>
    <text x="{lx_high:.1f}" y="{ly_high:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{_ARC_HIGH_COLOR}">HIGH</text>
    <g transform="translate({cx:.1f}, {cy:.1f})">
      <g class="sg-needle-{uid}">
        <!-- Tapered speedometer shaft + sharp arrow head pointing at active risk arc -->
        <polygon points="-4.5,0 -1.8,-92 1.8,-92 4.5,0" fill="{_NEEDLE_COLOR}"/>
        <polygon points="0,-116 -7.5,-90 0,-95 7.5,-90" fill="{accent_col}" stroke="{_NEEDLE_COLOR}" stroke-width="1.2"/>
      </g>
      <circle cx="0" cy="0" r="10.5" fill="{_NEEDLE_COLOR}"/>
      <circle cx="0" cy="0" r="4.5" fill="#ffffff"/>
    </g>
  </svg>
  <div style="margin-top:-6px;display:flex;justify-content:center;align-items:baseline;gap:10px;flex-wrap:wrap;">
    <span style="font-weight:800;font-size:{score_sz};color:#0f172a;line-height:1.1;">{score_text}</span>
    <span style="font-size:0.78rem;font-weight:700;padding:3px 10px;border-radius:999px;
                 background:{pill_bg};color:{accent_col};">{html.escape(risk_band)}</span>
  </div>
  {subtitle_html}
</div>
""".strip()
