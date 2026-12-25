"""Lightweight OpenCV annotation overlays for live webcam preview."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

FrameCallback = Callable[[np.ndarray, float], bool | None]

POSE_BONES: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_ankle"),
    ("right_hip", "right_ankle"),
)


def draw_header_banner(
    canvas: np.ndarray,
    status_text: str,
    color_bgr: tuple[int, int, int],
    elapsed_s: float,
    total_s: float | None = None,
) -> np.ndarray:
    """Render a high-contrast status header with elapsed/target timer onto canvas."""
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, 34), (20, 24, 30), -1)
    timer = f"{elapsed_s:.1f}s / {total_s:.0f}s" if total_s else f"{elapsed_s:.1f}s"
    cv2.putText(
        canvas,
        status_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color_bgr,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        timer,
        (max(10, w - 135), 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 235, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_gaze_overlay(
    frame_bgr: np.ndarray,
    *,
    iris_points_px: list[tuple[int, int]] | None = None,
    corner_points_px: list[tuple[int, int]] | None = None,
    on_screen: bool | None = None,
    yaw_deg: float | None = None,
    signed_yaw_deg: float | None = None,
    elapsed_s: float = 0.0,
    total_s: float | None = None,
    calib_prompt: str | None = None,
    calib_target_deg: float | None = None,
) -> np.ndarray:
    """Draw iris centers, eye corners, gaze status, and live head-degree calibration HUD."""
    canvas = frame_bgr.copy()
    if on_screen is True:
        label = f"GAZE: ON-SCREEN (yaw {yaw_deg:.1f} deg)" if yaw_deg is not None else "GAZE: ON-SCREEN"
        color = (70, 220, 120)
    elif on_screen is False:
        label = f"GAZE: AWAY (yaw {yaw_deg:.1f} deg)" if yaw_deg is not None else "GAZE: AWAY"
        color = (60, 80, 245)
    else:
        label = "GAZE: NO FACE DETECTED"
        color = (0, 210, 255)

    for pt in corner_points_px or ():
        cv2.circle(canvas, pt, 2, (255, 220, 80), -1)
    for pt in iris_points_px or ():
        cv2.circle(canvas, pt, 4, color, -1)

    if calib_prompt:
        h, w = canvas.shape[:2]
        bar_y0 = max(40, h - 54)
        cv2.rectangle(canvas, (0, bar_y0), (w, h), (18, 22, 28), -1)
        cur_deg = signed_yaw_deg if signed_yaw_deg is not None else (yaw_deg or 0.0)
        in_band = False
        if calib_target_deg is not None and signed_yaw_deg is not None:
            if abs(calib_target_deg) < 1.0:
                in_band = abs(cur_deg) <= 6.0
            else:
                min_turn = max(6.0, 0.55 * abs(calib_target_deg))
                in_band = min_turn <= abs(cur_deg) <= (abs(calib_target_deg) + 18.0)
        hud_color = (70, 220, 120) if in_band else (0, 200, 255)
        state_tag = "ANGLE READY" if in_band else "ADJUST HEAD"
        hud_text = (
            f"{calib_prompt} | Live: {cur_deg:+.1f} deg [{state_tag}]"
            if signed_yaw_deg is not None
            else f"{calib_prompt} | Align face in camera"
        )
        cv2.putText(
            canvas,
            hud_text,
            (10, bar_y0 + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            hud_color,
            1,
            cv2.LINE_AA,
        )
        # Visual degree gauge bar (-30 deg .. 0 .. +30 deg)
        gx0, gx1, gy = 14, w - 14, bar_y0 + 38
        cv2.line(canvas, (gx0, gy), (gx1, gy), (110, 118, 128), 2)
        mid_x = (gx0 + gx1) // 2
        cv2.line(canvas, (mid_x, gy - 6), (mid_x, gy + 6), (220, 225, 230), 1)
        if calib_target_deg is not None and abs(calib_target_deg) >= 1.0:
            for sgn in (-1.0, 1.0):
                tx = int(mid_x + np.clip((sgn * abs(calib_target_deg)) / 30.0, -1.0, 1.0) * (gx1 - gx0) * 0.5)
                cv2.circle(canvas, (tx, gy), 5, (255, 210, 80), 1)
        if signed_yaw_deg is not None:
            nx = int(mid_x + np.clip(cur_deg / 30.0, -1.0, 1.0) * (gx1 - gx0) * 0.5)
            cv2.circle(canvas, (nx, gy), 6, hud_color, -1)

    return draw_header_banner(canvas, label, color, elapsed_s, total_s)


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    points_norm: dict[str, tuple[float, float]] | None,
    *,
    station_label: str = "POSE",
    elapsed_s: float = 0.0,
    total_s: float | None = None,
) -> np.ndarray:
    """Draw normalized 2D pose skeleton bones and joint markers onto a BGR copy."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if not points_norm:
        return draw_header_banner(
            canvas,
            f"{station_label}: NO BODY DETECTED",
            (0, 210, 255),
            elapsed_s,
            total_s,
        )

    px_map = {
        name: (int(np.clip(x, 0.0, 1.0) * w), int(np.clip(y, 0.0, 1.0) * h))
        for name, (x, y) in points_norm.items()
    }
    for joint_a, joint_b in POSE_BONES:
        if joint_a in px_map and joint_b in px_map:
            cv2.line(canvas, px_map[joint_a], px_map[joint_b], (80, 220, 150), 2, cv2.LINE_AA)
    for pt in px_map.values():
        cv2.circle(canvas, pt, 4, (255, 190, 40), -1)

    return draw_header_banner(
        canvas,
        f"{station_label}: TRACKING ({len(px_map)} pts)",
        (70, 220, 120),
        elapsed_s,
        total_s,
    )
