"""Shared pose landmark extraction and OpenPose BODY_25 adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from senseguard.capture.preview import FrameCallback, draw_pose_overlay
from senseguard.capture.video_stream import frame_to_mp_image, iter_video_frames

# Verified against mediapipe.tasks.python.vision.PoseLandmark
MEDIAPIPE_POSE_INDICES: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
}

# Verified against OpenPose BODY_25 specification
OPENPOSE_BODY25_INDICES: dict[str, int] = {
    "nose": 0,
    "right_shoulder": 2,
    "right_elbow": 3,
    "right_wrist": 4,
    "left_shoulder": 5,
    "left_elbow": 6,
    "left_wrist": 7,
    "right_hip": 9,
    "right_ankle": 11,
    "left_hip": 12,
    "left_ankle": 14,
    "left_heel": 21,
    "right_heel": 24,
}


@dataclass(slots=True)
class PoseFrame:
    """Normalized 2D pose keypoints at a single frame timestamp."""

    timestamp_s: float
    points: dict[str, tuple[float, float]]
    aspect_ratio: float = 1.0


def extract_pose_points_from_result(
    result: Any,
    min_visibility: float = 0.3,
) -> dict[str, tuple[float, float]] | None:
    """Extract normalized 2D pose coordinates from PoseLandmarkerResult."""
    if not result.pose_landmarks:
        return None
    landmarks = result.pose_landmarks[0]
    points: dict[str, tuple[float, float]] = {}
    for name, idx in MEDIAPIPE_POSE_INDICES.items():
        lm = landmarks[idx]
        vis = getattr(lm, "visibility", 1.0)
        if vis is not None and vis < min_visibility:
            continue
        points[name] = (float(lm.x), float(lm.y))
    return points


def extract_pose_frames_from_video(
    source: int | str | Path,
    model_path: str | Path,
    *,
    width: int = 640,
    height: int = 480,
    target_fps: int = 15,
    fourcc: str = "MJPG",
    max_duration_s: float | None = None,
    frame_stride: int = 1,
    min_visibility: float = 0.3,
    frame_callback: FrameCallback | None = None,
    station_label: str = "POSE",
) -> tuple[list[PoseFrame], int, float]:
    """Run MediaPipe PoseLandmarker sequentially on a camera or video file."""
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(
            f"PoseLandmarker bundle not found: {model_file}. Run scripts/download_models.py first."
        )

    base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    pose_frames: list[PoseFrame] = []
    total_frames = 0
    first_ts_ms: int | None = None
    last_ts_ms = 0

    detector = vision.PoseLandmarker.create_from_options(options)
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

            mp_image = frame_to_mp_image(vf.frame_bgr)
            result = detector.detect_for_video(mp_image, vf.timestamp_ms)
            points = extract_pose_points_from_result(result, min_visibility=min_visibility)
            if points is not None:
                fh, fw = vf.frame_bgr.shape[:2]
                ar = float(fw / fh) if fh > 0 else 1.0
                pose_frames.append(PoseFrame(timestamp_s=elapsed_s, points=points, aspect_ratio=ar))

            if frame_callback is not None:
                annotated = draw_pose_overlay(
                    vf.frame_bgr,
                    points,
                    station_label=station_label,
                    elapsed_s=elapsed_s,
                    total_s=max_duration_s,
                )
                if frame_callback(annotated, elapsed_s) is False:
                    break
    finally:
        detector.close()

    duration_s = (
        max(0.0, (last_ts_ms - first_ts_ms) / 1000.0)
        if first_ts_ms is not None
        else 0.0
    )
    return pose_frames, total_frames, duration_s


def pose_frames_from_openpose_body25(
    keypoints_seq: np.ndarray,
    *,
    fps: float = 30.0,
    min_confidence: float = 0.2,
) -> list[PoseFrame]:
    """Convert a (T, 25, 3) OpenPose BODY_25 array into PoseFrame objects.

    Enables validating stimming and balance logic on public skeleton benchmarks
    such as MMASD and OpenPose ADOS without needing raw video files.
    """
    arr = np.asarray(keypoints_seq, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] < 25 or arr.shape[2] < 3:
        raise ValueError(f"Expected (T, 25+, 3) OpenPose array, got shape {arr.shape}.")
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")

    frames: list[PoseFrame] = []
    for t_idx in range(arr.shape[0]):
        points: dict[str, tuple[float, float]] = {}
        for name, idx in OPENPOSE_BODY25_INDICES.items():
            x, y, conf = arr[t_idx, idx, 0], arr[t_idx, idx, 1], arr[t_idx, idx, 2]
            if conf >= min_confidence and (x != 0.0 or y != 0.0):
                points[name] = (float(x), float(y))
        frames.append(PoseFrame(timestamp_s=t_idx / fps, points=points))
    return frames


# Verified against DREAM dream.1.1.json / dream.1.2.json (note upstream 'sholder_' spelling)
DREAM_JOINT_ALIASES: dict[str, tuple[str, ...]] = {
    "nose": ("head",),
    "left_shoulder": ("sholder_left", "shoulder_left"),
    "right_shoulder": ("sholder_right", "shoulder_right"),
    "left_elbow": ("elbow_left",),
    "right_elbow": ("elbow_right",),
    "left_wrist": ("wrist_left",),
    "right_wrist": ("wrist_right",),
}


def pose_frames_from_dream_session(
    session_data: dict[str, Any],
    *,
    min_confidence: float = 0.5,
    max_frames: int | None = None,
) -> tuple[list[PoseFrame], int, float]:
    """Convert a DREAM JSON session dictionary into frontal (x, -y) PoseFrame objects.

    DREAM stores 3D upper-body coordinates in millimeters with +x right, +y up,
    and +z depth; negating y aligns vertical orientation with MediaPipe/OpenCV.
    """
    skeleton = session_data.get("skeleton")
    if not isinstance(skeleton, dict) or not skeleton:
        return [], 0, 0.0

    fps = float(session_data.get("frame_rate") or 25.0)
    if fps <= 0.0:
        fps = 25.0

    resolved: dict[str, tuple[list[Any], list[Any], list[Any]]] = {}
    total_frames = 0
    for target_name, candidates in DREAM_JOINT_ALIASES.items():
        for src_name in candidates:
            joint = skeleton.get(src_name)
            if isinstance(joint, dict) and "x" in joint and "y" in joint:
                xs = joint["x"]
                ys = joint["y"]
                confs = joint.get("confidence") or [1.0] * len(xs)
                total_frames = max(total_frames, len(xs))
                resolved[target_name] = (xs, ys, confs)
                break

    if total_frames <= 0 or not resolved:
        return [], 0, 0.0

    n_use = min(total_frames, max_frames) if max_frames is not None else total_frames
    frames: list[PoseFrame] = []
    for idx in range(n_use):
        pts: dict[str, tuple[float, float]] = {}
        for name, (xs, ys, confs) in resolved.items():
            if idx >= len(xs) or idx >= len(ys):
                continue
            xv = xs[idx]
            yv = ys[idx]
            cf = confs[idx] if idx < len(confs) else 1.0
            if xv is not None and yv is not None and cf is not None and float(cf) >= min_confidence:
                pts[name] = (float(xv), -float(yv))
        if pts:
            frames.append(PoseFrame(timestamp_s=idx / fps, points=pts))

    duration_s = (n_use - 1) / fps if n_use > 1 else 0.0
    return frames, n_use, duration_s


# Verified against Dryad doi:10.5061/dryad.s7h44j150 Kinect v2 25-joint .xlsx headers
KINECT_V2_JOINT_MAP: dict[str, str] = {
    "Head": "nose",
    "ShoulderLeft": "left_shoulder",
    "ShoulderRight": "right_shoulder",
    "ElbowLeft": "left_elbow",
    "ElbowRight": "right_elbow",
    "WristLeft": "left_wrist",
    "WristRight": "right_wrist",
    "HipLeft": "left_hip",
    "HipRight": "right_hip",
    "KneeLeft": "left_knee",
    "KneeRight": "right_knee",
    "AnkleLeft": "left_ankle",
    "AnkleRight": "right_ankle",
}


def _parse_hms_ms_timestamp(raw: str) -> float | None:
    parts = raw.strip().split(":")
    if len(parts) != 4:
        return None
    try:
        h, m, sec, ms = (float(p) for p in parts)
        return h * 3600.0 + m * 60.0 + sec + ms / 1000.0
    except ValueError:
        return None


def pose_frames_from_kinect_v2_xlsx(
    xlsx_path: str | Path,
    *,
    fallback_fps: float = 30.0,
) -> tuple[list[PoseFrame], int, float]:
    """Convert a Dryad Kinect v2 3D skeleton .xlsx file into frontal (x, -y) PoseFrames.

    Kinect v2 stores 3D joint positions in meters (+x right, +y up, +z depth);
    negating y aligns vertical orientation with MediaPipe/OpenCV while keeping
    metric aspect_ratio=1.0.
    """
    path = Path(xlsx_path)
    if not path.is_file():
        raise FileNotFoundError(f"Kinect v2 xlsx not found: {path}")

    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sr = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sr.findall("s:si", ns):
                strings.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = sheet.findall(".//s:sheetData/s:row", ns)

    if len(rows) < 2:
        return [], 0, 0.0

    def _col_idx(ref: str) -> int:
        m = re.match(r"([A-Z]+)", ref)
        if not m:
            return 0
        idx = 0
        for ch in m.group(1):
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        return idx - 1

    def _row_dict(row_el: ET.Element) -> dict[int, str]:
        out: dict[int, str] = {}
        for cell in row_el.findall("s:c", ns):
            val_el = cell.find("s:v", ns)
            if val_el is None or val_el.text is None:
                continue
            ci = _col_idx(cell.attrib.get("r", "A1"))
            if cell.attrib.get("t") == "s":
                out[ci] = strings[int(val_el.text)]
            else:
                out[ci] = val_el.text
        return out

    header = _row_dict(rows[0])
    joint_cols = {
        KINECT_V2_JOINT_MAP[name.strip()]: col_i
        for col_i, name in header.items()
        if name.strip() in KINECT_V2_JOINT_MAP
    }
    if not joint_cols:
        return [], len(rows) - 1, 0.0

    frames: list[PoseFrame] = []
    t0: float | None = None
    for row_idx, row_el in enumerate(rows[1:]):
        rd = _row_dict(row_el)
        parsed_t = _parse_hms_ms_timestamp(rd.get(0, ""))
        if parsed_t is not None:
            if t0 is None:
                t0 = parsed_t
            ts = max(0.0, parsed_t - t0)
        else:
            ts = row_idx / max(fallback_fps, 1.0)

        pts: dict[str, tuple[float, float]] = {}
        for sg_name, ci in joint_cols.items():
            if ci in rd and (ci + 1) in rd:
                try:
                    xv = float(rd[ci])
                    yv = -float(rd[ci + 1])
                    if math.isfinite(xv) and math.isfinite(yv):
                        pts[sg_name] = (xv, yv)
                except ValueError:
                    continue
        if pts:
            frames.append(PoseFrame(timestamp_s=ts, points=pts, aspect_ratio=1.0))

    total_frames = len(rows) - 1
    duration_s = (
        max(0.0, frames[-1].timestamp_s - frames[0].timestamp_s)
        if len(frames) >= 2
        else (total_frames / max(fallback_fps, 1.0))
    )
    return frames, total_frames, duration_s
