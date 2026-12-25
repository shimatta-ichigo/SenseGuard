"""Station 1A: Eye-contact and screen-gaze analysis using MediaPipe FaceLandmarker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from senseguard.capture.preview import FrameCallback, draw_gaze_overlay
from senseguard.capture.video_stream import frame_to_mp_image, iter_video_frames
from senseguard.config import project_root
from senseguard.modules.calibrator_io import load_calibrator
from senseguard.schemas import CalibrationProfile, TaskResult


@lru_cache(maxsize=4)
def _load_gaze_calibrator(path_str: str) -> dict[str, Any] | None:
    return load_calibrator(path_str, model_key="model_1d")

# Verified against mediapipe.tasks.python.vision.FaceLandmarksConnections
LEFT_EYE_CORNERS = (362, 263)
RIGHT_EYE_CORNERS = (33, 133)
LEFT_EYE_LIDS = (386, 374)
RIGHT_EYE_LIDS = (159, 145)
LEFT_IRIS_RING = (474, 475, 476, 477)
RIGHT_IRIS_RING = (469, 470, 471, 472)
BLINK_EAR_THRESHOLD = 0.14
BLINK_BS_THRESHOLD = 0.58


@dataclass(slots=True)
class GazeFrameObservation:
    """Extracted ocular and head-pose measurements for a single detected face frame."""

    timestamp_s: float
    iris_x: float
    iris_y: float
    yaw_deg: float
    pitch_deg: float
    ear: float = 0.28
    blink_score: float = 0.0

    @property
    def is_blink(self) -> bool:
        """Return True when EAR or neural eyeBlink blendshapes indicate closed eyelids."""
        return float(self.ear) < BLINK_EAR_THRESHOLD or float(self.blink_score) > BLINK_BS_THRESHOLD


def _eye_aspect_ratio(
    landmarks: list[Any],
    corner_pair: tuple[int, int],
    lid_pair: tuple[int, int],
) -> float:
    c1, c2 = landmarks[corner_pair[0]], landmarks[corner_pair[1]]
    u, l = landmarks[lid_pair[0]], landmarks[lid_pair[1]]
    w = math.hypot(float(c2.x) - float(c1.x), float(c2.y) - float(c1.y))
    h = math.hypot(float(l.x) - float(u.x), float(l.y) - float(u.y))
    return float(h / max(w, 1e-6))


def _eye_iris_ratio(
    landmarks: list[Any],
    corner_pair: tuple[int, int],
    iris_ring: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Project iris center onto the rotated eye-corner axis so head roll never mixes X and Y."""
    p1 = landmarks[corner_pair[0]]
    p2 = landmarks[corner_pair[1]]
    c_l, c_r = (p1, p2) if float(p1.x) <= float(p2.x) else (p2, p1)
    dx = float(c_r.x) - float(c_l.x)
    dy = float(c_r.y) - float(c_l.y)
    span = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / span, dy / span
    vx, vy = -uy, ux  # downward unit normal in image (+Y=down) coordinates

    iris_x = sum(float(landmarks[idx].x) for idx in iris_ring) / len(iris_ring)
    iris_y = sum(float(landmarks[idx].y) for idx in iris_ring) / len(iris_ring)

    proj_x = (iris_x - float(c_l.x)) * ux + (iris_y - float(c_l.y)) * uy
    ratio_x = float(np.clip(proj_x / span, 0.0, 1.0))

    mid_x = 0.5 * (float(c_l.x) + float(c_r.x))
    mid_y = 0.5 * (float(c_l.y) + float(c_r.y))
    proj_y = (iris_x - mid_x) * vx + (iris_y - mid_y) * vy
    ratio_y = float(np.clip(0.5 + proj_y / (0.45 * span), 0.0, 1.0))
    return ratio_x, ratio_y


_EYE_BLENDSHAPE_KEYS: tuple[str, ...] = (
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookInLeft",
    "eyeLookOutRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
)


def _extract_blendshape_gaze(result: Any) -> tuple[float, float, float] | None:
    """Extract MediaPipe neural ocular gaze (bs_x, bs_y in [-1, 1]) and blink score ([0, 1]).

    Verified sign convention on selfie-mirrored frames:
      bs_x < 0 = looking image-LEFT,  bs_x > 0 = looking image-RIGHT
      bs_y < 0 = looking image-UP,    bs_y > 0 = looking image-DOWN
    """
    bs_list = getattr(result, "face_blendshapes", None)
    if not bs_list or not bs_list[0]:
        return None
    b = {str(cat.category_name): float(cat.score) for cat in bs_list[0]}
    if not any(k in b for k in _EYE_BLENDSHAPE_KEYS):
        return None
    bs_x = 0.5 * (
        (b.get("eyeLookInRight", 0.0) + b.get("eyeLookOutLeft", 0.0))
        - (b.get("eyeLookInLeft", 0.0) + b.get("eyeLookOutRight", 0.0))
    )
    bs_y = 0.5 * (
        (b.get("eyeLookDownLeft", 0.0) + b.get("eyeLookDownRight", 0.0))
        - (b.get("eyeLookUpLeft", 0.0) + b.get("eyeLookUpRight", 0.0))
    )
    bs_blink = 0.5 * (b.get("eyeBlinkLeft", 0.0) + b.get("eyeBlinkRight", 0.0))
    return (
        float(np.clip(bs_x, -1.0, 1.0)),
        float(np.clip(bs_y, -1.0, 1.0)),
        float(np.clip(bs_blink, 0.0, 1.0)),
    )


def _head_angles_from_matrix(matrix: np.ndarray) -> tuple[float, float]:
    """Compute yaw and pitch (degrees) from MediaPipe 4x4 facial transform matrix."""
    mat = np.asarray(matrix, dtype=np.float64)
    nx, ny, nz = float(mat[0, 2]), float(mat[1, 2]), float(mat[2, 2])
    yaw_deg = math.degrees(math.atan2(nx, abs(nz) + 1e-6))
    pitch_deg = math.degrees(math.atan2(ny, math.hypot(nx, nz) + 1e-6))
    return yaw_deg, pitch_deg


def verify_calibration_step(
    step_name: str,
    observations: list[GazeFrameObservation],
    *,
    center_yaw_deg: float = 0.0,
    target_yaw_deg: float = 15.0,
    other_side_rel_yaw_deg: float | None = None,
    center_pitch_deg: float = 0.0,
    target_pitch_deg: float = 10.0,
    other_side_rel_pitch_deg: float | None = None,
    center_iris_x: float | None = None,
    center_iris_y: float | None = None,
    other_side_rel_iris: float | None = None,
    allow_iris_only: bool = False,
) -> tuple[bool, float, str]:
    """Validate that captured head pose / ocular gaze reached the requested calibration target."""
    if len(observations) < 3:
        return False, 0.0, f"{step_name.title()} capture failed: fewer than 3 valid face frames detected."

    med_yaw = float(np.median([o.yaw_deg for o in observations]))
    med_pitch = float(np.median([o.pitch_deg for o in observations]))
    med_ix = float(np.median([o.iris_x for o in observations]))
    med_iy = float(np.median([o.iris_y for o in observations]))

    if step_name == "center":
        if abs(med_yaw) > 22.0:
            return (
                False,
                round(med_yaw, 1),
                f"Center yaw is {med_yaw:+.1f} deg (>22 deg off-axis); face the camera directly and retry.",
            )
        return True, round(med_yaw, 1), f"Center locked at baseline yaw {med_yaw:+.1f} deg."

    if step_name in ("up", "down"):
        rel_pitch = med_pitch - center_pitch_deg
        rel_iy = (med_iy - center_iris_y) if center_iris_y is not None else 0.0
        min_pitch = max(4.5, 0.45 * float(target_pitch_deg))
        max_pitch = float(target_pitch_deg) + 20.0
        iris_ok = allow_iris_only and abs(rel_iy) >= 0.040
        pitch_ok = abs(rel_pitch) >= min_pitch

        if not (pitch_ok or iris_ok):
            return (
                False,
                round(rel_pitch, 1),
                f"Look slightly further {step_name} toward the target dot (pitch {rel_pitch:+.1f} deg).",
            )
        if abs(rel_pitch) > max_pitch:
            return (
                False,
                round(rel_pitch, 1),
                f"{step_name.title()} tilt too wide ({rel_pitch:+.1f} deg > {max_pitch:.0f} deg). Keep face visible.",
            )
        if step_name == "down":
            same_pitch = (
                other_side_rel_pitch_deg is not None
                and abs(other_side_rel_pitch_deg) >= min_pitch
                and abs(rel_pitch) >= min_pitch
                and (rel_pitch * other_side_rel_pitch_deg) >= 0.0
            )
            same_iris = (
                allow_iris_only
                and other_side_rel_iris is not None
                and abs(other_side_rel_iris) >= 0.035
                and abs(rel_iy) >= 0.035
                and (rel_iy * other_side_rel_iris) >= 0.0
            )
            opp_iris = (
                allow_iris_only
                and other_side_rel_iris is not None
                and abs(other_side_rel_iris) >= 0.035
                and abs(rel_iy) >= 0.035
                and (rel_iy * other_side_rel_iris) < 0.0
            )
            if same_pitch and not opp_iris:
                return (
                    False,
                    round(rel_pitch, 1),
                    "Look to the opposite vertical edge (down toward the bottom dot).",
                )
            if same_iris and not (
                other_side_rel_pitch_deg is not None
                and abs(other_side_rel_pitch_deg) >= min_pitch
                and abs(rel_pitch) >= min_pitch
                and (rel_pitch * other_side_rel_pitch_deg) < 0.0
            ):
                return (
                    False,
                    round(rel_pitch, 1),
                    "Look to the opposite vertical edge (down toward the bottom dot).",
                )
        return (
            True,
            round(rel_pitch, 1),
            f"{step_name.title()} locked at pitch {rel_pitch:+.1f} deg.",
        )

    rel_yaw = med_yaw - center_yaw_deg
    rel_ix = (med_ix - center_iris_x) if center_iris_x is not None else 0.0
    min_turn = max(6.0, 0.55 * float(target_yaw_deg))
    soft_turn = max(5.0, 0.45 * float(target_yaw_deg))
    max_turn = float(target_yaw_deg) + 18.0

    iris_ok = allow_iris_only and abs(rel_ix) >= 0.060
    yaw_ok = abs(rel_yaw) >= (soft_turn if allow_iris_only else min_turn)

    if not (yaw_ok or iris_ok):
        return (
            False,
            round(rel_yaw, 1),
            f"{step_name.title()} turn too small ({rel_yaw:+.1f} deg vs. target {target_yaw_deg:.0f} deg). Turn head further and retry.",
        )
    if abs(rel_yaw) > max_turn:
        return (
            False,
            round(rel_yaw, 1),
            f"{step_name.title()} turn too wide ({rel_yaw:+.1f} deg > {max_turn:.0f} deg). Keep face visible and retry.",
        )
    if other_side_rel_yaw_deg is not None:
        yaw_same = abs(other_side_rel_yaw_deg) >= soft_turn and abs(rel_yaw) >= soft_turn and (rel_yaw * other_side_rel_yaw_deg) >= 0.0
        iris_opp = (
            allow_iris_only
            and other_side_rel_iris is not None
            and abs(other_side_rel_iris) >= 0.045
            and abs(rel_ix) >= 0.045
            and (rel_ix * other_side_rel_iris) < 0.0
        )
        iris_same = (
            allow_iris_only
            and other_side_rel_iris is not None
            and abs(other_side_rel_iris) >= 0.045
            and abs(rel_ix) >= 0.045
            and (rel_ix * other_side_rel_iris) >= 0.0
        )
        if (not allow_iris_only and (rel_yaw * other_side_rel_yaw_deg) >= 0.0) or (yaw_same and not iris_opp) or (
            iris_same and not (abs(rel_yaw) >= soft_turn and (rel_yaw * other_side_rel_yaw_deg) < 0.0)
        ):
            return (
                False,
                round(rel_yaw, 1),
                f"{step_name.title()} turned the same direction as the opposite step ({rel_yaw:+.1f} vs. {other_side_rel_yaw_deg:+.1f} deg). Turn to the other side.",
            )
    return (
        True,
        round(rel_yaw, 1),
        f"{step_name.title()} locked at {rel_yaw:+.1f} deg (target +/-{target_yaw_deg:.0f} deg).",
    )


def _compute_calibration_rms_deg(groups: list[list[GazeFrameObservation]]) -> float | None:
    """Compute angular RMS stability jitter (degrees) across locked calibration stages."""
    sq_errs: list[float] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        my = float(np.median([o.yaw_deg for o in grp]))
        mp = float(np.median([o.pitch_deg for o in grp]))
        for o in grp:
            sq_errs.append((o.yaw_deg - my) ** 2 + (o.pitch_deg - mp) ** 2)
    if not sq_errs:
        return None
    return round(float(math.sqrt(sum(sq_errs) / len(sq_errs))), 2)


def calibrate_from_observations(
    center_obs: list[GazeFrameObservation],
    left_obs: list[GazeFrameObservation] | None = None,
    right_obs: list[GazeFrameObservation] | None = None,
    *,
    up_obs: list[GazeFrameObservation] | None = None,
    down_obs: list[GazeFrameObservation] | None = None,
    target_yaw_deg: float = 15.0,
    target_pitch_deg: float = 10.0,
    allow_iris_only: bool = False,
) -> CalibrationProfile:
    """Build a 3-point or 5-point 2D screen & head-angle CalibrationProfile from observations."""
    if not center_obs:
        raise ValueError("Center gaze calibration observations cannot be empty.")

    center_x = float(np.median([o.iris_x for o in center_obs]))
    center_y = float(np.median([o.iris_y for o in center_obs]))
    yaw_off = float(np.median([o.yaw_deg for o in center_obs]))
    pitch_off = float(np.median([o.pitch_deg for o in center_obs]))

    left_x = float(np.median([o.iris_x for o in left_obs])) if left_obs else max(0.0, center_x - 0.15)
    right_x = float(np.median([o.iris_x for o in right_obs])) if right_obs else min(1.0, center_x + 0.15)
    left_rel_yaw = (
        float(np.median([o.yaw_deg for o in left_obs])) - yaw_off if left_obs else -float(target_yaw_deg)
    )
    right_rel_yaw = (
        float(np.median([o.yaw_deg for o in right_obs])) - yaw_off if right_obs else float(target_yaw_deg)
    )

    up_y = float(np.median([o.iris_y for o in up_obs])) if up_obs else max(0.0, center_y - 0.12)
    down_y = float(np.median([o.iris_y for o in down_obs])) if down_obs else min(1.0, center_y + 0.12)
    up_rel_pitch = (
        float(np.median([o.pitch_deg for o in up_obs])) - pitch_off if up_obs else -float(target_pitch_deg)
    )
    down_rel_pitch = (
        float(np.median([o.pitch_deg for o in down_obs])) - pitch_off if down_obs else float(target_pitch_deg)
    )

    deg_ok = False
    if left_obs and right_obs:
        ok_c, _, _ = verify_calibration_step("center", center_obs, target_yaw_deg=target_yaw_deg)
        ok_l, rel_l, _ = verify_calibration_step(
            "left",
            left_obs,
            center_yaw_deg=yaw_off,
            target_yaw_deg=target_yaw_deg,
            center_iris_x=center_x,
            allow_iris_only=allow_iris_only,
        )
        ok_r, _, _ = verify_calibration_step(
            "right",
            right_obs,
            center_yaw_deg=yaw_off,
            target_yaw_deg=target_yaw_deg,
            other_side_rel_yaw_deg=rel_l if ok_l else None,
            center_iris_x=center_x,
            other_side_rel_iris=(left_x - center_x) if ok_l else None,
            allow_iris_only=allow_iris_only,
        )
        deg_ok = ok_c and ok_l and ok_r

    vert_ok = False
    if up_obs and down_obs:
        ok_u, rel_u, _ = verify_calibration_step(
            "up",
            up_obs,
            center_pitch_deg=pitch_off,
            target_pitch_deg=target_pitch_deg,
            center_iris_y=center_y,
            allow_iris_only=allow_iris_only,
        )
        ok_d, _, _ = verify_calibration_step(
            "down",
            down_obs,
            center_pitch_deg=pitch_off,
            target_pitch_deg=target_pitch_deg,
            other_side_rel_pitch_deg=rel_u if ok_u else None,
            center_iris_y=center_y,
            other_side_rel_iris=(up_y - center_y) if ok_u else None,
            allow_iris_only=allow_iris_only,
        )
        vert_ok = ok_u and ok_d

    all_groups = [g for g in (center_obs, left_obs, right_obs, up_obs, down_obs) if g]
    rms_deg = _compute_calibration_rms_deg(all_groups)
    n_pts = 5 if (up_obs and down_obs) else 3

    return CalibrationProfile(
        center_iris_x=center_x,
        center_iris_y=center_y,
        left_iris_x=left_x,
        right_iris_x=right_x,
        up_iris_y=up_y,
        down_iris_y=down_y,
        yaw_offset_deg=yaw_off,
        pitch_offset_deg=pitch_off,
        calibrated=True,
        target_yaw_deg=float(target_yaw_deg),
        left_yaw_deg=round(left_rel_yaw, 2),
        right_yaw_deg=round(right_rel_yaw, 2),
        target_pitch_deg=float(target_pitch_deg),
        up_pitch_deg=round(up_rel_pitch, 2),
        down_pitch_deg=round(down_rel_pitch, 2),
        degree_verified=deg_ok,
        vertical_verified=vert_ok,
        calib_points=n_pts,
        calibration_rms_deg=rms_deg,
    )


def _solve_nonneg_ridge_2f(
    f1: np.ndarray,
    f2: np.ndarray,
    y: np.ndarray,
    ridge_lambda: float,
) -> tuple[float, float, float]:
    """Exact global optimum for min ||w0 + w1*f1 + w2*f2 - y||^2 + lam*(w1^2 + w2^2) s.t. w1>=0, w2>=0."""
    n = len(y)
    ones = np.ones(n, dtype=np.float64)
    lam = float(max(1e-6, ridge_lambda))
    best_obj = float("inf")
    best_w = (float(np.mean(y)), 0.0, 0.0)

    for active in ((1, 2), (1,), (2,), ()):
        cols = [ones]
        if 1 in active:
            cols.append(f1)
        if 2 in active:
            cols.append(f2)
        X = np.column_stack(cols)
        reg = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        for j in range(1, X.shape[1]):
            reg[j, j] = lam
        sol = np.linalg.solve(X.T @ X + reg, X.T @ y)
        w0 = float(sol[0])
        w1 = float(sol[1]) if active == (1, 2) or active == (1,) else 0.0
        w2 = float(sol[2]) if active == (1, 2) else (float(sol[1]) if active == (2,) else 0.0)
        if w1 < -1e-9 or w2 < -1e-9:
            continue
        w1 = max(0.0, w1)
        w2 = max(0.0, w2)
        pred = w0 + w1 * f1 + w2 * f2
        resid = pred - y
        obj = float(np.dot(resid, resid)) + lam * (w1 * w1 + w2 * w2)
        if obj < best_obj:
            best_obj = obj
            best_w = (w0, w1, w2)
    return best_w


def fit_affine_2d_calibration(
    point_samples: dict[str, tuple[tuple[float, float], list[GazeFrameObservation]]],
    *,
    face_scan_obs: list[GazeFrameObservation] | None = None,
    target_yaw_deg: float = 15.0,
    target_pitch_deg: float = 10.0,
    ridge_lambda_x: float = 0.08,
    ridge_lambda_y: float = 0.15,
    max_axis_err_pct: float = 14.0,
) -> CalibrationProfile:
    """Fit decoupled axis-aligned 3-parameter X/Y ridge models (df = 2 per axis).

    - Horizontal: ``sx = wx0 + wx1 * (d_ix / 0.12) + wx2 * (d_yaw / 15.0)`` with ``wx1, wx2 >= 0``
    - Vertical:   ``sy = wy0 + wy1 * (d_iy / 0.05) + wy2 * (-d_pitch / 10.0)`` with ``wy1, wy2 >= 0``
      (``-d_pitch`` accounts for MediaPipe OpenGL ``+Y=up`` vs screen ``+Y=down``).
    Per-axis error gates (``<= 14%``) prevent noisy eyelid/glasses Y jitter from corrupting X tracking.
    """
    valid_items: list[tuple[str, tuple[float, float], list[GazeFrameObservation]]] = []
    for name, (xy, obs) in point_samples.items():
        if not obs:
            continue
        non_blink = [o for o in obs if not o.is_blink]
        valid_items.append((name, (float(xy[0]), float(xy[1])), non_blink or list(obs)))
    if not valid_items:
        raise ValueError("Calibration point samples cannot be empty.")

    center_entry = next((obs for name, _xy, obs in valid_items if name == "center"), None)
    scan_clean = [o for o in (face_scan_obs or []) if not o.is_blink] or list(face_scan_obs or [])
    neutral_obs = center_entry or scan_clean or valid_items[0][2]
    center_x = float(np.median([o.iris_x for o in neutral_obs]))
    center_y = float(np.median([o.iris_y for o in neutral_obs]))
    yaw_off = float(np.median([o.yaw_deg for o in neutral_obs]))
    pitch_off = float(np.median([o.pitch_deg for o in neutral_obs]))

    f_ix: list[float] = []
    f_yaw: list[float] = []
    f_iy: list[float] = []
    f_pitch_down: list[float] = []
    targets_x: list[float] = []
    targets_y: list[float] = []
    left_xs: list[float] = []
    right_xs: list[float] = []
    top_ys: list[float] = []
    bot_ys: list[float] = []
    left_yaws: list[float] = []
    right_yaws: list[float] = []
    top_pitches: list[float] = []
    bot_pitches: list[float] = []
    all_groups: list[list[GazeFrameObservation]] = []
    if scan_clean:
        all_groups.append(scan_clean)

    for _name, (tx, ty), obs in valid_items:
        all_groups.append(obs)
        mx = float(np.median([o.iris_x for o in obs]))
        my = float(np.median([o.iris_y for o in obs]))
        myaw = float(np.median([o.yaw_deg for o in obs]))
        mpitch = float(np.median([o.pitch_deg for o in obs]))
        f_ix.append((mx - center_x) / 0.12)
        f_yaw.append((myaw - yaw_off) / 15.0)
        f_iy.append((my - center_y) / 0.10)
        f_pitch_down.append(-(mpitch - pitch_off) / 10.0)
        targets_x.append(tx)
        targets_y.append(ty)
        if tx < 0.35:
            left_xs.append(mx)
            left_yaws.append(myaw - yaw_off)
        elif tx > 0.65:
            right_xs.append(mx)
            right_yaws.append(myaw - yaw_off)
        if ty < 0.35:
            top_ys.append(my)
            top_pitches.append(mpitch - pitch_off)
        elif ty > 0.65:
            bot_ys.append(my)
            bot_pitches.append(mpitch - pitch_off)

    left_x = float(np.mean(left_xs)) if left_xs else max(0.0, center_x - 0.15)
    right_x = float(np.mean(right_xs)) if right_xs else min(1.0, center_x + 0.15)
    up_y = float(np.mean(top_ys)) if top_ys else max(0.0, center_y - 0.05)
    down_y = float(np.mean(bot_ys)) if bot_ys else min(1.0, center_y + 0.05)
    left_rel_yaw = float(np.mean(left_yaws)) if left_yaws else -float(target_yaw_deg)
    right_rel_yaw = float(np.mean(right_yaws)) if right_yaws else float(target_yaw_deg)
    up_rel_pitch = float(np.mean(top_pitches)) if top_pitches else float(target_pitch_deg)
    down_rel_pitch = float(np.mean(bot_pitches)) if bot_pitches else -float(target_pitch_deg)

    affine_wx: tuple[float, float, float] | None = None
    affine_wy: tuple[float, float, float] | None = None
    err_x_pct: float | None = None
    err_y_pct: float | None = None
    reproj_err_pct: float | None = None

    if len(targets_x) >= 4:
        arr_ix = np.asarray(f_ix, dtype=np.float64)
        arr_yaw = np.asarray(f_yaw, dtype=np.float64)
        arr_iy = np.asarray(f_iy, dtype=np.float64)
        arr_pd = np.asarray(f_pitch_down, dtype=np.float64)
        yx = np.asarray(targets_x, dtype=np.float64)
        yy = np.asarray(targets_y, dtype=np.float64)

        wx = _solve_nonneg_ridge_2f(arr_ix, arr_yaw, yx, ridge_lambda_x)
        pred_x = wx[0] + wx[1] * arr_ix + wx[2] * arr_yaw
        ex = pred_x - yx
        err_x_pct = round(float(np.sqrt(np.mean(ex * ex)) * 100.0), 2)
        if err_x_pct <= max_axis_err_pct and float(np.max(pred_x) - np.min(pred_x)) >= 0.35:
            affine_wx = (round(wx[0], 6), round(wx[1], 6), round(wx[2], 6))

        wy = _solve_nonneg_ridge_2f(arr_iy, arr_pd, yy, ridge_lambda_y)
        pred_y = wy[0] + wy[1] * arr_iy + wy[2] * arr_pd
        ey = pred_y - yy
        err_y_pct = round(float(np.sqrt(np.mean(ey * ey)) * 100.0), 2)
        if err_y_pct <= max_axis_err_pct and float(np.max(pred_y) - np.min(pred_y)) >= 0.25:
            affine_wy = (round(wy[0], 6), round(wy[1], 6), round(wy[2], 6))

        if affine_wx is not None and affine_wy is not None:
            reproj_err_pct = round(float(np.sqrt(np.mean(ex * ex + ey * ey)) * 100.0), 2)
        elif affine_wx is not None:
            reproj_err_pct = err_x_pct
        else:
            reproj_err_pct = round(float(np.sqrt(np.mean(ex * ex + ey * ey)) * 100.0), 2)

    rms_deg = _compute_calibration_rms_deg(all_groups)
    h_span_ok = abs(right_x - left_x) >= 0.04 or abs(right_rel_yaw - left_rel_yaw) >= 8.0
    v_span_ok = (down_y - up_y) >= 0.015 or (up_rel_pitch - down_rel_pitch) >= 4.0

    return CalibrationProfile(
        center_iris_x=center_x,
        center_iris_y=center_y,
        left_iris_x=left_x,
        right_iris_x=right_x,
        up_iris_y=up_y,
        down_iris_y=down_y,
        yaw_offset_deg=yaw_off,
        pitch_offset_deg=pitch_off,
        calibrated=True,
        target_yaw_deg=float(target_yaw_deg),
        left_yaw_deg=round(left_rel_yaw, 2),
        right_yaw_deg=round(right_rel_yaw, 2),
        target_pitch_deg=float(target_pitch_deg),
        up_pitch_deg=round(up_rel_pitch, 2),
        down_pitch_deg=round(down_rel_pitch, 2),
        degree_verified=bool(affine_wx is not None or h_span_ok),
        vertical_verified=bool(affine_wy is not None or (affine_wx is None and v_span_ok)),
        calib_points=len(valid_items),
        calibration_rms_deg=rms_deg,
        affine_x_weights=affine_wx,
        affine_y_weights=affine_wy,
        affine_err_x_pct=err_x_pct,
        affine_err_y_pct=err_y_pct,
        affine_reproj_err_pct=reproj_err_pct,
    )


def _is_gaze_on_screen(
    iris_x: float,
    yaw_deg: float,
    pitch_deg: float,
    profile: CalibrationProfile,
    cfg: dict[str, Any],
    *,
    iris_y: float | None = None,
) -> tuple[bool, float]:
    margin = float(cfg.get("iris_margin_ratio", 0.18))
    max_yaw = float(cfg.get("max_yaw_deg", 22.0))
    max_pitch = float(cfg.get("max_pitch_deg", 18.0))
    rel_yaw = abs(yaw_deg - profile.yaw_offset_deg)
    rel_pitch = abs(pitch_deg - profile.pitch_offset_deg)

    # Decoupled axis-aligned 2D affine evaluation with independent per-axis quality gates
    if profile.has_affine_x:
        iy_val = float(iris_y) if iris_y is not None else float(profile.center_iris_y)
        pred = profile.predict_screen_xy(iris_x, iy_val, yaw_deg, pitch_deg)
        if pred is not None:
            sx, sy = pred
            pad_x = min(0.20, max(0.10, margin * 0.85))
            x_ok = (-pad_x <= sx <= 1.0 + pad_x) and rel_yaw <= (max_yaw + 12.0)
            if profile.has_affine_y:
                pad_y = min(0.22, max(0.12, margin))
                y_ok = (-pad_y <= sy <= 1.0 + pad_y) and rel_pitch <= (max_pitch + 12.0)
            else:
                y_ok = rel_pitch <= max_pitch
            return (x_ok and y_ok), rel_yaw

    bound_low, bound_high = profile.horizontal_bounds(margin=margin)
    # Use calibrated 2D vertical iris bounds whenever 5-point vertical calibration was completed
    vert_iris_ok = True
    if profile.vertical_verified and iris_y is not None:
        v_margin = min(margin, 0.12)
        v_low, v_high = profile.vertical_bounds(margin=v_margin)
        vert_iris_ok = v_low <= iris_y <= v_high
    on_screen = (
        rel_yaw <= max_yaw
        and rel_pitch <= max_pitch
        and bound_low <= iris_x <= bound_high
        and vert_iris_ok
    )
    return on_screen, rel_yaw


def score_gaze_observations(
    observations: list[GazeFrameObservation],
    total_frames: int,
    duration_s: float,
    calib: CalibrationProfile | None,
    cfg: dict[str, Any],
) -> TaskResult:
    """Compute eye-contact/on-screen social gaze metrics and 0-100 risk score."""
    if total_frames <= 0 or duration_s <= 0.0:
        return TaskResult(
            task_name="gaze",
            completed=False,
            risk_score=None,
            confidence=0.0,
            duration_s=0.0,
            error_reason="No video frames captured during gaze station.",
        )

    detection_ratio = len(observations) / total_frames
    min_detection_ratio = float(cfg.get("min_detection_ratio", 0.40))
    if not observations or detection_ratio < min_detection_ratio:
        return TaskResult(
            task_name="gaze",
            completed=False,
            risk_score=None,
            confidence=round(detection_ratio, 3),
            duration_s=round(duration_s, 2),
            metrics={"detection_ratio": round(detection_ratio, 4), "detected_frames": len(observations)},
            error_reason=(
                f"Insufficient face detection ({detection_ratio:.1%} < {min_detection_ratio:.0%})."
            ),
        )

    profile = calib or CalibrationProfile()
    on_screen_flags: list[float] = []
    t_series: list[float] = []
    iris_series: list[float] = []
    yaw_series: list[float] = []

    aversion_count = 0
    longest_fixation_s = 0.0
    fixation_start_s: float | None = None
    off_start_s: float | None = None
    off_counted = False

    last_on_screen: bool | None = None
    for obs in observations:
        if obs.is_blink and last_on_screen is not None:
            on_screen = last_on_screen
            rel_yaw = abs(obs.yaw_deg - profile.yaw_offset_deg)
        else:
            on_screen, rel_yaw = _is_gaze_on_screen(
                obs.iris_x, obs.yaw_deg, obs.pitch_deg, profile, cfg, iris_y=obs.iris_y
            )
            last_on_screen = on_screen

        t_series.append(round(obs.timestamp_s, 3))
        iris_series.append(round(obs.iris_x, 4))
        yaw_series.append(round(rel_yaw, 2))
        on_screen_flags.append(1.0 if on_screen else 0.0)

        if on_screen:
            if fixation_start_s is None:
                fixation_start_s = obs.timestamp_s
            longest_fixation_s = max(longest_fixation_s, obs.timestamp_s - fixation_start_s)
            off_start_s = None
            off_counted = False
        else:
            fixation_start_s = None
            if off_start_s is None:
                off_start_s = obs.timestamp_s
            if not off_counted and (obs.timestamp_s - off_start_s) >= 0.4:
                aversion_count += 1
                off_counted = True

    social_gaze_ratio = sum(on_screen_flags) / len(on_screen_flags)
    iris_dispersion = float(
        math.hypot(
            float(np.std([o.iris_x for o in observations])),
            float(np.std([o.iris_y for o in observations])),
        )
    )
    gaze_cal = _load_gaze_calibrator(str(project_root() / "models" / "gaze_calibrator.json"))
    figshare_asd_prob: float | None = None
    if gaze_cal is not None:
        figshare_asd_prob = round(
            float(gaze_cal["model_1d"].predict_proba([[social_gaze_ratio]])[0, 1]),
            4,
        )

    risk_score = round(float(np.clip(100.0 * (1.0 - social_gaze_ratio), 0.0, 100.0)), 2)
    confidence = round(min(1.0, detection_ratio / 0.85), 3)

    metrics: dict[str, float | int | str | bool] = {
        "social_gaze_ratio": round(social_gaze_ratio, 4),
        "aversion_count": aversion_count,
        "longest_fixation_s": round(longest_fixation_s, 2),
        "iris_dispersion": round(iris_dispersion, 4),
        "detection_ratio": round(detection_ratio, 4),
        "calibrated": profile.calibrated,
        "degree_verified": profile.degree_verified,
        "vertical_verified": profile.vertical_verified,
        "calib_points": profile.calib_points,
        "calib_target_yaw_deg": round(profile.target_yaw_deg, 1),
        "calib_yaw_offset_deg": round(profile.yaw_offset_deg, 1),
        "calib_pitch_offset_deg": round(profile.pitch_offset_deg, 1),
    }
    if profile.calibration_rms_deg is not None:
        metrics["calib_rms_deg"] = profile.calibration_rms_deg
    if profile.has_affine_x:
        metrics["calib_model"] = "affine_2d" if profile.has_affine_y else "affine_x_pitch_y"
    if profile.affine_err_x_pct is not None:
        metrics["calib_err_x_pct"] = profile.affine_err_x_pct
    if profile.affine_err_y_pct is not None:
        metrics["calib_err_y_pct"] = profile.affine_err_y_pct
    if profile.affine_reproj_err_pct is not None:
        metrics["calib_reproj_err_pct"] = profile.affine_reproj_err_pct
    if figshare_asd_prob is not None:
        metrics["figshare_asd_prob"] = figshare_asd_prob
        metrics["gaze_calibrator"] = f"Figshare-20113592 (n={gaze_cal.get('n_subjects', 57)})"

    return TaskResult(
        task_name="gaze",
        completed=True,
        risk_score=risk_score,
        confidence=confidence,
        duration_s=round(duration_s, 2),
        metrics=metrics,
        series={
            "t_s": t_series,
            "on_screen": on_screen_flags,
            "iris_x": iris_series,
            "yaw_deg": yaw_series,
        },
        notes="Screen-engaged gaze estimate via iris ratio + head pose transformation.",
    )


def process_gaze_result(
    result: Any,
    frame_bgr: np.ndarray,
    timestamp_s: float,
    profile: CalibrationProfile,
    cfg: dict[str, Any],
    *,
    render_overlay: bool = False,
    total_s: float | None = None,
    calib_prompt: str | None = None,
    calib_target_deg: float | None = None,
) -> tuple[GazeFrameObservation | None, np.ndarray | None, bool | None]:
    """Extract GazeFrameObservation and optional annotated overlay from FaceLandmarkerResult."""
    if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
        annotated = (
            draw_gaze_overlay(
                frame_bgr,
                elapsed_s=timestamp_s,
                total_s=total_s,
                calib_prompt=calib_prompt,
                calib_target_deg=calib_target_deg,
            )
            if render_overlay
            else None
        )
        return None, annotated, None

    lm = result.face_landmarks[0]
    lx, ly = _eye_iris_ratio(lm, LEFT_EYE_CORNERS, LEFT_IRIS_RING)
    rx, ry = _eye_iris_ratio(lm, RIGHT_EYE_CORNERS, RIGHT_IRIS_RING)
    ear_val = 0.5 * (
        _eye_aspect_ratio(lm, LEFT_EYE_CORNERS, LEFT_EYE_LIDS)
        + _eye_aspect_ratio(lm, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS)
    )
    if result.facial_transformation_matrixes:
        yaw_deg, pitch_deg = _head_angles_from_matrix(result.facial_transformation_matrixes[0])
    else:
        yaw_deg, pitch_deg = 0.0, 0.0

    geom_ix = 0.5 * (lx + rx)
    geom_iy = 0.5 * (ly + ry)
    bs = _extract_blendshape_gaze(result)
    if bs is not None:
        bs_x, bs_y, bs_blink = bs
        neural_ix = float(np.clip(0.5 + 0.40 * bs_x, 0.0, 1.0))
        neural_iy = float(np.clip(0.5 + 0.42 * bs_y, 0.0, 1.0))
        iris_x = float(np.clip(0.30 * geom_ix + 0.70 * neural_ix, 0.0, 1.0))
        iris_y = float(np.clip(0.20 * geom_iy + 0.80 * neural_iy, 0.0, 1.0))
        blink_score = round(bs_blink, 4)
    else:
        iris_x = geom_ix
        iris_y = geom_iy
        blink_score = 0.0

    obs = GazeFrameObservation(
        timestamp_s=timestamp_s,
        iris_x=iris_x,
        iris_y=iris_y,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        ear=round(ear_val, 4),
        blink_score=blink_score,
    )
    on_screen, rel_yaw = _is_gaze_on_screen(iris_x, yaw_deg, pitch_deg, profile, cfg, iris_y=obs.iris_y)

    annotated = None
    if render_overlay:
        fh, fw = frame_bgr.shape[:2]
        l_px = (
            int(sum(lm[i].x for i in LEFT_IRIS_RING) / len(LEFT_IRIS_RING) * fw),
            int(sum(lm[i].y for i in LEFT_IRIS_RING) / len(LEFT_IRIS_RING) * fh),
        )
        r_px = (
            int(sum(lm[i].x for i in RIGHT_IRIS_RING) / len(RIGHT_IRIS_RING) * fw),
            int(sum(lm[i].y for i in RIGHT_IRIS_RING) / len(RIGHT_IRIS_RING) * fh),
        )
        corners_px = [
            (int(lm[idx].x * fw), int(lm[idx].y * fh))
            for idx in (*LEFT_EYE_CORNERS, *RIGHT_EYE_CORNERS)
        ]
        annotated = draw_gaze_overlay(
            frame_bgr,
            iris_points_px=[l_px, r_px],
            corner_points_px=corners_px,
            on_screen=on_screen,
            yaw_deg=rel_yaw,
            signed_yaw_deg=yaw_deg - profile.yaw_offset_deg,
            elapsed_s=timestamp_s,
            total_s=total_s,
            calib_prompt=calib_prompt,
            calib_target_deg=calib_target_deg,
        )
    return obs, annotated, on_screen


def analyze_gaze_video(
    source: int | str | Path,
    model_path: str | Path,
    cfg: dict[str, Any],
    *,
    calib: CalibrationProfile | None = None,
    width: int = 640,
    height: int = 480,
    target_fps: int = 15,
    fourcc: str = "MJPG",
    max_duration_s: float | None = None,
    frame_stride: int = 1,
    frame_callback: FrameCallback | None = None,
) -> TaskResult:
    """Capture frames sequentially and run MediaPipe FaceLandmarker gaze analysis."""
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(
            f"FaceLandmarker bundle not found: {model_file}. Run scripts/download_models.py first."
        )

    base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    profile = calib or CalibrationProfile()
    observations: list[GazeFrameObservation] = []
    total_frames = 0
    first_ts_ms: int | None = None
    last_ts_ms = 0

    detector = vision.FaceLandmarker.create_from_options(options)
    try:
        for vf in iter_video_frames(
            source,
            width=width,
            height=height,
            target_fps=target_fps,
            fourcc=fourcc,
            max_duration_s=max_duration_s,
            frame_stride=frame_stride,
        ):
            total_frames += 1
            if first_ts_ms is None:
                first_ts_ms = vf.timestamp_ms
            last_ts_ms = vf.timestamp_ms
            elapsed_s = (vf.timestamp_ms - first_ts_ms) / 1000.0

            result = detector.detect_for_video(frame_to_mp_image(vf.frame_bgr), vf.timestamp_ms)
            obs, annotated, _ = process_gaze_result(
                result,
                vf.frame_bgr,
                elapsed_s,
                profile,
                cfg,
                render_overlay=(frame_callback is not None),
                total_s=max_duration_s,
            )
            if obs is not None:
                observations.append(obs)
            if frame_callback is not None and annotated is not None:
                if frame_callback(annotated, elapsed_s) is False:
                    break
    finally:
        detector.close()

    duration_s = (
        max(0.0, (last_ts_ms - first_ts_ms) / 1000.0)
        if first_ts_ms is not None
        else 0.0
    )
    return score_gaze_observations(observations, total_frames, duration_s, calib, cfg)
