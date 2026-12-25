"""Real-time screening engine, hands-free AutoCalibrator, and MJPEG/telemetry publisher."""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import os
import platform
import re
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from senseguard.capture.live_service import LiveCameraService, LiveTrialBuffer
from senseguard.capture.recorder import (
    AsyncVideoRecorder,
    build_station_zip_bytes,
    default_recordings_dir,
    list_recorded_videos,
    list_recorded_videos_by_station,
    make_recording_output_path,
    migrate_flat_recordings,
    resolve_recording_path,
)
from senseguard.capture.stimulus import (
    HDMIStimulusController,
    generate_default_stimulus_video,
)
from senseguard.capture.video_stream import frame_to_mp_image, open_camera_capture
from senseguard.config import AppConfig, load_config, project_root
from senseguard.fusion.scoring import fuse_session
from senseguard.fusion.taxonomy import STATION_CITATIONS, classify_station_result
from senseguard.modules.gaze import (
    GazeFrameObservation,
    calibrate_from_observations,
    fit_affine_2d_calibration,
    process_gaze_result,
    verify_calibration_step,
)
from senseguard.modules.pose_utils import PoseFrame, extract_pose_points_from_result
from senseguard.reporting.excel_export import (
    DEFAULT_EXCEL_FILENAME,
    render_session_excel_bytes,
)
from senseguard.reporting.gauge import render_risk_gauge_png
from senseguard.reporting.pdf_export import render_session_pdf_bytes
from senseguard.reporting.thermal_printer import (
    build_thermal_test_receipt,
    discover_thermal_printers,
    format_thermal_receipt,
    resolve_thermal_printer,
    send_escpos_bytes,
)
from senseguard.schemas import (
    TASK_NAMES,
    CalibrationProfile,
    SessionReport,
    TaskResult,
    normalize_gender,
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
PhaseKey = Literal[
    "idle",
    "calibrating",
    "recording",
    "transition",
    "await_continue",
    "audio_recording",
    "replaying",
]

TASK_LABELS: dict[str, str] = {
    "gaze": "Eye Gaze",
    "stimming": "Movement",
    "audio": "Child Audio",
    "balance": "Balance Beam",
}

TASK_WEIGHTS_PCT: dict[str, int] = {
    "gaze": 30,
    "stimming": 30,
    "audio": 25,
    "balance": 15,
}

# Clean minimal anti-aliased pose connections (zero chunky OpenCV banner chrome)
_POSE_CONNECTIONS: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


_LEFT_EYE_EDGES: tuple[tuple[int, int], ...] = tuple(
    (int(c.start), int(c.end)) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE
)
_RIGHT_EYE_EDGES: tuple[tuple[int, int], ...] = tuple(
    (int(c.start), int(c.end)) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE
)
_LEFT_IRIS_EDGES: tuple[tuple[int, int], ...] = tuple(
    (int(c.start), int(c.end)) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS
)
_RIGHT_IRIS_EDGES: tuple[tuple[int, int], ...] = tuple(
    (int(c.start), int(c.end)) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS
)


def extract_face_box(
    face_landmarks: Any,
    *,
    aspect_ratio: float = 16.0 / 9.0,
) -> dict[str, float] | None:
    """Compute normalized face bounding box (cx, cy, w, h, edges) and aspect-corrected head roll."""
    if not face_landmarks:
        return None
    xs = [float(lm.x) for lm in face_landmarks]
    ys = [float(lm.y) for lm in face_landmarks]
    if not xs or not ys:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    roll_deg = 0.0
    if len(face_landmarks) > 263:
        p_a = face_landmarks[33]
        p_b = face_landmarks[263]
        left_eye, right_eye = (p_a, p_b) if float(p_a.x) <= float(p_b.x) else (p_b, p_a)
        dx = max(1e-6, (float(right_eye.x) - float(left_eye.x)) * max(0.5, float(aspect_ratio)))
        dy = float(right_eye.y) - float(left_eye.y)
        roll_deg = math.degrees(math.atan2(dy, dx))
    return {
        "cx": round(0.5 * (x0 + x1), 4),
        "cy": round(0.5 * (y0 + y1), 4),
        "w": round(x1 - x0, 4),
        "h": round(y1 - y0, 4),
        "x0": round(x0, 4),
        "x1": round(x1, 4),
        "y0": round(y0, 4),
        "y1": round(y1, 4),
        "roll_deg": round(roll_deg, 1),
    }


_PREFERRED_MIC_KEYWORDS: tuple[str, ...] = (
    "razer",
    "seiren",
    "blue",
    "yeti",
    "fifine",
    "boya",
    "samson",
    "rode",
    "hyperx",
    "shure",
    "audio-technica",
    "maono",
    "tonor",
    "elgato",
    "quadcast",
    "usb pnp",
    "condenser",
    "microphone",
)
_WEBCAM_MIC_KEYWORDS: tuple[str, ...] = (
    "camtech",
    "ringo",
    "hd video",
    "webcam",
    "uvc",
    "brio",
)


def pick_preferred_usb_mic(mics: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer a dedicated external USB microphone (e.g. Razer Seiren Mini) over generic webcam mics."""
    for m in mics:
        low = str(m.get("name", "")).lower()
        if any(k in low for k in _PREFERRED_MIC_KEYWORDS) and not any(k in low for k in _WEBCAM_MIC_KEYWORDS):
            return m
    return None


def hardware_prefs_path() -> Path:
    """Return host-local hardware preference JSON path (preserved across -CodeOnly deploys)."""
    override = os.environ.get("SENSEGUARD_HARDWARE_PREFS", "").strip()
    if override:
        return Path(override)
    return project_root() / "data" / "hardware_prefs.json"


def _db_to_meter_pct(db: float) -> float:
    """Map dBFS [-60, -6] smoothly to a 0-100% live VU meter percentage."""
    return round(max(0.0, min(100.0, (db + 60.0) / 54.0 * 100.0)), 1)


def _classify_mic_noise(db: float) -> tuple[str, str]:
    if db < -50.0:
        return "silent", "No Signal / Muted"
    if db < -30.0:
        return "quiet", "Quiet Room · Ready"
    if db < -6.0:
        return "speech", "Voice / Signal Active"
    return "clipping", "Too Loud · Lower Gain"


class LiveMicMonitor:
    """Continuous non-blocking sounddevice VU/dB monitor with ALSA native-rate & stereo fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream: Any = None
        self._active: bool = False
        self._owner: str = ""
        self._device_index: int | None = None
        self._device_name: str = ""
        self._sample_rate: int = 16000
        self._rms: float = 0.0
        self._db: float = -60.0
        self._peak_db: float = -60.0
        self._peak_ts: float = 0.0
        self._error: str | None = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def owner(self) -> str:
        with self._lock:
            return self._owner

    def start(
        self,
        device_index: int | None,
        *,
        device_name: str = "",
        target_sr: int = 16000,
        owner: str = "settings",
    ) -> dict[str, Any]:
        self.stop()

        def _callback(indata: np.ndarray, _frames: int, _time_info: object, _status: object) -> None:
            arr = np.asarray(indata, dtype=np.float32)
            mono = np.mean(arr, axis=1) if arr.ndim > 1 else arr.reshape(-1)
            if len(mono) == 0:
                return
            rms = float(np.sqrt(np.mean(mono * mono)))
            db = float(20.0 * math.log10(max(rms, 1e-6)))
            now = time.monotonic()
            with self._lock:
                self._rms = rms
                self._db = db
                dt = max(0.0, now - self._peak_ts)
                decayed_peak = self._peak_db - dt * 12.0
                if db >= decayed_peak:
                    self._peak_db = db
                else:
                    self._peak_db = max(-60.0, decayed_peak)
                self._peak_ts = now

        def _open_stream(cap_sr: int, cap_ch: int) -> Any:
            block = max(256, int(round(cap_sr * 0.05)))
            st = sd.InputStream(
                samplerate=cap_sr,
                channels=cap_ch,
                dtype="float32",
                device=device_index,
                blocksize=block,
                callback=_callback,
            )
            st.start()
            return st

        with self._lock:
            self._rms = 0.0
            self._db = -60.0
            self._peak_db = -60.0
            self._peak_ts = time.monotonic()
            self._error = None

        chosen_sr = int(target_sr)
        stream: Any = None
        try:
            stream = _open_stream(chosen_sr, 1)
        except sd.PortAudioError:
            info = sd.query_devices(device_index, "input") if device_index is not None else sd.query_devices(kind="input")
            nat_sr = int(round(float(info.get("default_samplerate", 48000) or 48000)))
            max_ch = max(1, int(info.get("max_input_channels", 1) or 1))
            chosen_sr = nat_sr
            try:
                stream = _open_stream(nat_sr, 1)
            except sd.PortAudioError:
                stream = _open_stream(nat_sr, max_ch)

        with self._lock:
            self._stream = stream
            self._active = True
            self._owner = owner
            self._device_index = device_index
            self._device_name = device_name
            self._sample_rate = chosen_sr
            self._error = None
        return self.snapshot()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            st = self._stream
            self._stream = None
            self._active = False
            self._owner = ""
        if st is not None:
            try:
                st.stop()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if self._active:
                dt = max(0.0, now - self._peak_ts)
                peak_db = max(-60.0, self._peak_db - dt * 12.0)
                db = self._db
                rms = self._rms
            else:
                peak_db = -60.0
                db = -60.0
                rms = 0.0
            n_state, n_label = _classify_mic_noise(db)
            return {
                "active": self._active,
                "owner": self._owner,
                "device_index": self._device_index,
                "device_name": self._device_name,
                "sample_rate": self._sample_rate,
                "rms": round(rms, 5),
                "db": round(db, 1),
                "peak_db": round(peak_db, 1),
                "level_pct": _db_to_meter_pct(db) if self._active else 0.0,
                "peak_pct": _db_to_meter_pct(peak_db) if self._active else 0.0,
                "noise_state": n_state if self._active else "standby",
                "noise_label": n_label if self._active else "Mic monitor standby",
                "error": self._error,
            }


def _clean_v4l_model_name(raw: str, fallback: str) -> str:
    txt = str(raw or "").strip()
    if ":" in txt:
        parts = [p.strip() for p in txt.split(":", 1)]
        if parts[0] and parts[0].lower() == parts[1].lower():
            txt = parts[0]
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt or fallback


def discover_video_cameras(
    v4l_by_id_dir: Path | None = None,
    *,
    v4l_by_path_dir: Path | None = None,
    sys_v4l_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover real video capture cameras (filtering V4L2 metadata nodes and avoiding identical-serial collisions)."""
    explicit_id_only = v4l_by_id_dir is not None and v4l_by_path_dir is None
    by_id = v4l_by_id_dir if v4l_by_id_dir is not None else Path("/dev/v4l/by-id")
    by_path = v4l_by_path_dir if v4l_by_path_dir is not None else Path("/dev/v4l/by-path")
    sys_v4l = sys_v4l_dir if sys_v4l_dir is not None else Path("/sys/class/video4linux")

    is_linux_scan = sys.platform.startswith("linux") or v4l_by_id_dir is not None or v4l_by_path_dir is not None
    if is_linux_scan:
        by_id_names: dict[int, str] = {}
        if by_id.is_dir():
            for entry in sorted(by_id.iterdir()):
                name_low = entry.name.lower()
                if "video-index" in name_low and not name_low.endswith("video-index0"):
                    continue
                try:
                    target_name = entry.resolve().name
                except OSError:
                    continue
                m = re.fullmatch(r"video(\d+)", target_name)
                if not m:
                    continue
                idx = int(m.group(1))
                clean = re.sub(r"^usb-", "", entry.name)
                clean = re.sub(r"-video-index\d+$", "", clean)
                clean = re.sub(r"[_-]+\d{6,}$", "", clean)
                clean = re.sub(r"[_-]+", " ", clean).strip() or f"USB Camera {idx}"
                by_id_names.setdefault(idx, clean)

        # Prefer /dev/v4l/by-path when available because identical cheap USB webcams share serials and collide in by-id
        raw_cams: list[tuple[int, str, str]] = []
        seen_idx: set[int] = set()
        if not explicit_id_only and by_path.is_dir():
            for entry in sorted(by_path.iterdir()):
                name_low = entry.name.lower()
                if "video-index" in name_low and not name_low.endswith("video-index0"):
                    continue
                # Focus on real USB/CSI camera capture links, skipping Pi internal ISP/codec nodes
                if "usb-" not in name_low and "csi" not in name_low:
                    continue
                try:
                    target_name = entry.resolve().name
                except OSError:
                    continue
                m = re.fullmatch(r"video(\d+)", target_name)
                if not m:
                    continue
                idx = int(m.group(1))
                if idx in seen_idx:
                    continue
                seen_idx.add(idx)
                port_m = re.search(r"usb-[0-9]+:([0-9.]+):", entry.name)
                port_tag = f"USB {port_m.group(1)}" if port_m else ""
                sys_name = ""
                name_file = sys_v4l / f"video{idx}" / "name"
                if name_file.is_file():
                    try:
                        sys_name = name_file.read_text(encoding="utf-8", errors="ignore").strip()
                    except OSError:
                        sys_name = ""
                model_name = _clean_v4l_model_name(
                    by_id_names.get(idx) or sys_name,
                    f"USB Camera {idx}",
                )
                raw_cams.append((idx, model_name, port_tag))

        # Include any capture camera present in /dev/v4l/by-id not already discovered via by-path
        for idx, nm in sorted(by_id_names.items()):
            if idx not in seen_idx:
                seen_idx.add(idx)
                raw_cams.append((idx, nm, ""))

        if raw_cams:
            raw_cams.sort(key=lambda item: item[0])
            name_counts: dict[str, int] = {}
            for _, nm, _ in raw_cams:
                name_counts[nm] = name_counts.get(nm, 0) + 1
            seen_name: dict[str, int] = {}
            out: list[dict[str, Any]] = []
            for idx, nm, port_tag in raw_cams:
                if name_counts[nm] > 1:
                    seen_name[nm] = seen_name.get(nm, 0) + 1
                    disp_name = f"{nm} #{seen_name[nm]}"
                else:
                    disp_name = nm
                port_suffix = f", {port_tag}" if port_tag else ""
                out.append(
                    {
                        "index": idx,
                        "name": disp_name,
                        "port": port_tag,
                        "label": f"Camera {idx} · {disp_name} (/dev/video{idx}{port_suffix})",
                    }
                )
            return out

    return [{"index": i, "name": f"Camera {i}", "port": "", "label": f"Camera {i}"} for i in range(6)]


def compose_dual_balance_frame(
    frame1: np.ndarray,
    frame2: np.ndarray,
    *,
    label1: str = "BEAM CAM 1",
    label2: str = "BEAM CAM 2",
    pane_width: int = 800,
) -> np.ndarray:
    """Place two Balance Beam camera feeds cleanly side-by-side at HD width preserving native aspect ratio."""
    target_w = max(320, int(pane_width))
    h1, w1 = frame1.shape[:2]
    aspect = (float(h1) / float(w1)) if w1 > 0 else 0.5625
    target_h = int(round(target_w * aspect))
    target_h = max(360, min(640, target_h - (target_h % 2)))

    def _fit_pane(src: np.ndarray) -> np.ndarray:
        sh, sw = src.shape[:2]
        if (sh, sw) == (target_h, target_w):
            return src.copy()
        interp = cv2.INTER_LINEAR if (_is_raspberry_pi_arm() or sw < target_w) else cv2.INTER_AREA
        return cv2.resize(src, (target_w, target_h), interpolation=interp)

    left = _fit_pane(frame1)
    right = _fit_pane(frame2)

    for pane, lbl in ((left, label1), (right, label2)):
        (tw, _th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
        cv2.rectangle(pane, (12, 12), (max(176, 36 + tw), 40), (18, 18, 20), -1)
        cv2.putText(
            pane,
            lbl,
            (22, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    divider = np.full((target_h, 2, 3), 24, dtype=np.uint8)
    return np.hstack([left, divider, right])


def fuse_dual_balance_results(res1: TaskResult, res2: TaskResult) -> TaskResult:
    """Combine Station 3 Balance Beam results from two camera angles conservatively and transparently."""
    ok1 = bool(res1.completed and res1.risk_score is not None)
    ok2 = bool(res2.completed and res2.risk_score is not None)

    if ok1 and ok2 and res1.risk_score is not None and res2.risk_score is not None:
        r1 = float(res1.risk_score)
        r2 = float(res2.risk_score)
        s1 = int(res1.metrics.get("step_off_count", 0) or 0)
        s2 = int(res2.metrics.get("step_off_count", 0) or 0)
        # Preserve step-off risk from either camera angle; otherwise fuse both views equally
        fused_risk = round(max(r1, r2) if (s1 > 0 or s2 > 0) else 0.5 * (r1 + r2), 2)
        merged_metrics = dict(res1.metrics)
        merged_metrics.update(
            {
                "dual_camera_active": True,
                "cam1_risk_score": round(r1, 2),
                "cam2_risk_score": round(r2, 2),
                "cam1_detection_ratio": round(float(res1.metrics.get("detection_ratio", 0.0) or 0.0), 4),
                "cam2_detection_ratio": round(float(res2.metrics.get("detection_ratio", 0.0) or 0.0), 4),
                "step_off_count": max(s1, s2),
                "sway_std_norm": round(
                    max(
                        float(res1.metrics.get("sway_std_norm", 0.0) or 0.0),
                        float(res2.metrics.get("sway_std_norm", 0.0) or 0.0),
                    ),
                    4,
                ),
                "mean_shoulder_tilt_deg": round(
                    max(
                        float(res1.metrics.get("mean_shoulder_tilt_deg", 0.0) or 0.0),
                        float(res2.metrics.get("mean_shoulder_tilt_deg", 0.0) or 0.0),
                    ),
                    2,
                ),
                "detection_ratio": round(
                    max(
                        float(res1.metrics.get("detection_ratio", 0.0) or 0.0),
                        float(res2.metrics.get("detection_ratio", 0.0) or 0.0),
                    ),
                    4,
                ),
            }
        )
        return TaskResult(
            task_name="balance",
            completed=True,
            risk_score=fused_risk,
            confidence=round(max(float(res1.confidence), float(res2.confidence)), 3),
            duration_s=round(max(float(res1.duration_s), float(res2.duration_s)), 2),
            metrics=merged_metrics,
            series=dict(res1.series or res2.series),
            notes="Dual-angle Balance Beam fusion (Cam 1 + Cam 2): lateral hip sway, shoulder tilt, step-offs, and Dryad gait calibration.",
            error_reason=None,
        )

    if ok1:
        m1 = dict(res1.metrics)
        m1["dual_camera_active"] = False
        return dataclasses.replace(res1, metrics=m1)

    if ok2:
        m2 = dict(res2.metrics)
        m2["dual_camera_active"] = True
        m2["cam1_completed"] = False
        return dataclasses.replace(res2, metrics=m2)

    return res1


def _is_raspberry_pi_arm(machine: str | None = None) -> bool:
    """Return True on ARM / Raspberry Pi hosts (aarch64, armv7l, armv6l)."""
    arch = (machine if machine is not None else platform.machine()).lower()
    return arch.startswith("arm") or arch == "aarch64"


def _preferred_web_resolution(cfg: AppConfig, *, machine: str | None = None) -> tuple[int, int]:
    """Use native 16:9 1280x720 MJPG for crisp widescreen preview & recordings (auto-falls back to 640x480 if rejected)."""
    _ = machine
    if cfg.hardware.frame_width <= 640:
        return 1280, 720
    return int(cfg.hardware.frame_width), int(cfg.hardware.frame_height)


def _dual_balance_profile(*, machine: str | None = None) -> tuple[int, int, int, int, float, int]:
    """Return (cap_w, cap_h, cap_fps, pane_w, pub_interval_s, jpeg_quality) for dual-Balance mode.

    On fanless Raspberry Pi 4B ARM64, native 640x480 @ 15 fps -> uncrushed 1282x480 (q=78, ~13 fps)
    eliminates cv2.resize overhead and cuts CPU heat by ~65% while staying +78% sharper than 479x359.
    """
    if _is_raspberry_pi_arm(machine):
        return 640, 480, 15, 640, 0.075, 78
    return 1280, 720, 30, 800, 0.045, 82


def _jpeg_stream_profile(*, machine: str | None = None) -> tuple[float, int, int]:
    """Return (min_publish_interval_s, max_width_px, jpeg_quality) tuned for desktop vs. Raspberry Pi 4B."""
    if _is_raspberry_pi_arm(machine):
        # 960x540 HD widescreen stream (quality 75) via fast INTER_LINEAR while MediaPipe runs at 384/256px
        return 0.030, 960, 75
    return 0.045, 960, 75


def _inference_max_width(step: str, *, machine: str | None = None) -> int:
    """Return MediaPipe inference width tuned for desktop vs. Raspberry Pi 4B ARM64."""
    if _is_raspberry_pi_arm(machine):
        if step in ("stimming", "balance"):
            return 256
        return 384
    return 640


def evaluate_face_position(
    face_box: dict[str, float] | None,
    yaw_deg: float | None = None,
) -> tuple[bool, str]:
    """Verify the full face sits upright and centered inside the visible head outline."""
    if face_box is None:
        return False, "No face detected: position head and shoulders inside the outline"
    w = float(face_box.get("w", 0.0))
    h = float(face_box.get("h", 0.0))
    cx = float(face_box.get("cx", 0.5))
    cy = float(face_box.get("cy", 0.5))
    x0 = float(face_box.get("x0", cx - 0.5 * w))
    x1 = float(face_box.get("x1", cx + 0.5 * w))
    y0 = float(face_box.get("y0", cy - 0.5 * h))
    y1 = float(face_box.get("y1", cy + 0.5 * h))
    roll_deg = face_box.get("roll_deg")

    if w < 0.14 or (h > 0.0 and h < 0.22):
        return False, "Move closer to the camera"
    if w > 0.36 or h > 0.56:
        return False, "Move slightly further back from camera"
    if cx < 0.42 or x0 < 0.31:
        return False, "Move right to center inside the outline"
    if cx > 0.58 or x1 > 0.69:
        return False, "Move left to center inside the outline"
    if cy < 0.34 or y0 < 0.14:
        return False, "Lower head slightly to center inside the outline"
    if cy > 0.56 or y1 > 0.74:
        return False, "Raise head slightly to center inside the outline"
    if roll_deg is not None and abs(float(roll_deg)) > 12.0:
        return False, "Keep head upright inside the outline"
    if yaw_deg is not None and abs(float(yaw_deg)) > 12.0:
        return False, "Face straight toward the camera"
    return True, "Head & shoulders positioned accurately"


def evaluate_pose_framing(
    step: str,
    pose_points: dict[str, tuple[float, float]] | None,
) -> dict[str, Any]:
    """Verify body visibility readiness for Station 1B (wrists + shoulders) and Station 3 (hips + ankles)."""
    def _in_view(pt: tuple[float, float] | None) -> bool:
        if pt is None:
            return False
        return 0.02 <= float(pt[0]) <= 0.98 and 0.02 <= float(pt[1]) <= 0.98

    if not pose_points:
        return {
            "status": "missing",
            "ready": False,
            "title": "NO SUBJECT DETECTED",
            "detail": "Position child in camera view",
        }

    if step == "stimming":
        shoulders_ok = all(_in_view(pose_points.get(k)) for k in ("left_shoulder", "right_shoulder"))
        wrists_ok = all(_in_view(pose_points.get(k)) for k in ("left_wrist", "right_wrist"))
        if shoulders_ok and wrists_ok:
            return {
                "status": "ready",
                "ready": True,
                "title": "UPPER BODY READY",
                "detail": "Shoulders & wrists visible in frame",
            }
        if shoulders_ok:
            return {
                "status": "adjust",
                "ready": False,
                "title": "WRISTS OUT OF FRAME",
                "detail": "Step slightly back so hands & arms are visible",
            }
        return {
            "status": "adjust",
            "ready": False,
            "title": "UPPER BODY CLIPPED",
            "detail": "Center torso & arms inside camera view",
        }

    if step == "balance":
        shoulders_ok = any(_in_view(pose_points.get(k)) for k in ("left_shoulder", "right_shoulder"))
        hips_ok = all(_in_view(pose_points.get(k)) for k in ("left_hip", "right_hip"))
        ankles_ok = any(_in_view(pose_points.get(k)) for k in ("left_ankle", "right_ankle"))
        if shoulders_ok and hips_ok and ankles_ok:
            return {
                "status": "ready",
                "ready": True,
                "title": "FULL BODY READY",
                "detail": "Torso, hips & feet visible in frame",
            }
        if not ankles_ok:
            return {
                "status": "adjust",
                "ready": False,
                "title": "FEET OUT OF FRAME",
                "detail": "Step back so ankles & full body fit in frame",
            }
        return {
            "status": "adjust",
            "ready": False,
            "title": "FULL BODY CLIPPED",
            "detail": "Center full standing body inside camera view",
        }

    return {
        "status": "missing",
        "ready": False,
        "title": "CAMERA READY",
        "detail": "Position subject in camera view",
    }


def compute_gaze_live_telemetry(
    obs: GazeFrameObservation | None,
    on_screen: bool | None,
    profile: CalibrationProfile,
    face_box: dict[str, float] | None,
    rolling_on_pct: float | None,
) -> dict[str, Any]:
    """Compute real-time degree-level gaze biometrics, off-screen direction, and 2D screen reticle point."""
    in_frame, pos_hint = evaluate_face_position(face_box, obs.yaw_deg if obs is not None else None)
    if obs is None:
        return {
            "status": "no_face",
            "direction": "No Face Detected",
            "on_screen": False,
            "yaw_deg": None,
            "pitch_deg": None,
            "iris_x": None,
            "iris_y": None,
            "gaze_x": None,
            "gaze_y": None,
            "rolling_on_pct": round(rolling_on_pct, 1) if rolling_on_pct is not None else None,
            "face_detected": False,
            "face_in_frame": False,
            "position_hint": pos_hint,
            "face_box": face_box,
        }

    rel_yaw = float(obs.yaw_deg) - float(profile.yaw_offset_deg)
    rel_pitch = float(obs.pitch_deg) - float(profile.pitch_offset_deg)
    if profile.has_affine_model:
        pred = profile.predict_screen_xy(obs.iris_x, obs.iris_y, obs.yaw_deg, obs.pitch_deg)
        if pred is not None:
            gaze_x, gaze_y = pred
        else:
            gaze_x, gaze_y = 0.5, 0.5
    else:
        iris_span_x = max(0.08, abs(float(profile.right_iris_x) - float(profile.left_iris_x)))
        iris_norm_x = (float(obs.iris_x) - float(profile.center_iris_x)) / (iris_span_x * 0.55)
        if profile.vertical_verified:
            iris_span_y = max(0.06, abs(float(profile.down_iris_y) - float(profile.up_iris_y)))
            iris_norm_y = (float(obs.iris_y) - float(profile.center_iris_y)) / (iris_span_y * 0.60)
            pitch_span = max(8.0, 0.5 * abs(float(profile.down_pitch_deg) - float(profile.up_pitch_deg)))
            # MediaPipe OpenGL +Y=up: looking down gives negative rel_pitch, so negate for screen +Y=down
            gaze_y = 0.5 + 0.5 * (0.55 * iris_norm_y + 0.45 * (-rel_pitch / pitch_span))
        else:
            iris_norm_y = (float(obs.iris_y) - float(profile.center_iris_y)) / 0.12
            gaze_y = 0.5 + 0.5 * (0.65 * iris_norm_y + 0.45 * (-rel_pitch / 16.0))
        # Normalized screen reticle coordinates: [0.0, 1.0] = on screen; outside = off-screen
        gaze_x = 0.5 + 0.5 * (0.65 * iris_norm_x + 0.45 * (rel_yaw / 20.0))
    gaze_x = max(-0.35, min(1.35, gaze_x))
    gaze_y = max(-0.35, min(1.35, gaze_y))

    is_on = bool(on_screen)
    if is_on:
        status = "on_screen"
        direction = "On-Screen Gaze"
    else:
        status = "looking_away"
        dx = gaze_x - 0.5
        dy = gaze_y - 0.5
        if abs(dx) >= abs(dy):
            direction = "Looking Left" if dx < 0.0 else "Looking Right"
        else:
            direction = "Looking Up" if dy < 0.0 else "Looking Down"

    return {
        "status": status,
        "direction": direction,
        "on_screen": is_on,
        "yaw_deg": round(rel_yaw, 1),
        "pitch_deg": round(rel_pitch, 1),
        "iris_x": round(float(obs.iris_x), 3),
        "iris_y": round(float(obs.iris_y), 3),
        "gaze_x": round(gaze_x, 3),
        "gaze_y": round(gaze_y, 3),
        "rolling_on_pct": round(rolling_on_pct, 1) if rolling_on_pct is not None else None,
        "face_detected": True,
        "face_in_frame": in_frame,
        "position_hint": pos_hint,
        "face_box": face_box,
    }


_X_LAYOUT_TARGETS: dict[str, tuple[float, float, str]] = {
    "center": (0.50, 0.50, "CENTER"),
    "top_left": (0.12, 0.16, "TOP LEFT"),
    "top_right": (0.88, 0.16, "TOP RIGHT"),
    "bottom_left": (0.12, 0.82, "BOTTOM LEFT"),
    "bottom_right": (0.88, 0.82, "BOTTOM RIGHT"),
}


class AutoCalibrator:
    """Hands-free gaze calibrator supporting 2-stage Face Scan + 5-Point X-Layout 2D Affine mode.

    In ``mode="two_stage_5pt"`` (default for live web screening):
      Stage 1: ``face_scan``   (1.5 s whole-face biometric outline scan -> locks neutral geometry)
      Stage 2: ``center``      [50%, 50%] -> ``top_left`` [12%, 16%] -> ``top_right`` [88%, 16%]
               -> ``bottom_left`` [12%, 82%] -> ``bottom_right`` [88%, 82%]
      Each Stage 2 dot waits ``0.25 s`` settle, requires real directional shift + steady low-jitter
      fixation for ``1.0 s`` to fill its green ring to 100%, then holds a visible ``0.35 s`` green
      checkmark confirmation before advancing. Operator can press Spacebar / click dot to capture
      immediately for uncooperative toddlers (ages 2-6).
    """

    def __init__(
        self,
        *,
        target_yaw_deg: float = 15.0,
        target_pitch_deg: float = 10.0,
        hold_required_s: float = 0.8,
        position_hold_s: float = 0.6,
        face_scan_hold_s: float = 1.5,
        settle_delay_s: float = 0.25,
        lock_flash_s: float = 0.35,
        require_position_gate: bool = False,
        include_vertical: bool = False,
        mode: Literal["legacy", "two_stage_5pt"] = "legacy",
        auto_skip_timeout_s: float | None = None,
    ) -> None:
        self.mode: Literal["legacy", "two_stage_5pt"] = mode
        self.target_yaw_deg = float(max(10.0, min(25.0, target_yaw_deg)))
        self.target_pitch_deg = float(max(7.0, min(18.0, target_pitch_deg)))
        self.hold_required_s = float(max(0.2, hold_required_s))
        self.position_hold_s = float(max(0.2, position_hold_s))
        self.face_scan_hold_s = float(max(0.3, face_scan_hold_s))
        self.settle_delay_s = float(max(0.0, settle_delay_s))
        self.lock_flash_s = float(max(0.0, lock_flash_s))
        self.require_position_gate = bool(require_position_gate) or (self.mode == "two_stage_5pt")
        self.include_vertical = bool(include_vertical) or (self.mode == "two_stage_5pt")
        if self.mode == "two_stage_5pt":
            self.stages: tuple[str, ...] = (
                "face_scan",
                "center",
                "top_left",
                "top_right",
                "bottom_left",
                "bottom_right",
            )
            self.total_points: int = 5
        else:
            base_steps = ("center", "left", "right", "up", "down") if self.include_vertical else ("center", "left", "right")
            self.stages = (("position",) + base_steps) if self.require_position_gate else base_steps
            self.total_points = 5 if self.include_vertical else 3
        self.auto_skip_timeout_s = float(auto_skip_timeout_s) if auto_skip_timeout_s is not None else None

        self.stage_index: int = 0
        self.stage_started_s: float | None = None
        self.hold_started_s: float | None = None
        self.misalign_started_s: float | None = None
        self.stage_buffer: list[GazeFrameObservation] = []
        self._stability_buf: deque[GazeFrameObservation] = deque(maxlen=3)
        self._stage_recent_obs: deque[GazeFrameObservation] = deque(maxlen=10)
        self._lock_flash_until_s: float | None = None
        self._pending_advance: bool = False
        self._pending_complete: bool = False

        self.position_verified: bool = not self.require_position_gate
        self.face_in_frame: bool = False
        self.face_scan_obs: list[GazeFrameObservation] = []
        self._point_samples: dict[str, tuple[tuple[float, float], list[GazeFrameObservation]]] = {}
        self._top_ref: dict[str, tuple[float, float]] = {}
        self.center_obs: list[GazeFrameObservation] = []
        self.left_obs: list[GazeFrameObservation] = []
        self.right_obs: list[GazeFrameObservation] = []
        self.up_obs: list[GazeFrameObservation] = []
        self.down_obs: list[GazeFrameObservation] = []
        self.center_yaw_deg: float = 0.0
        self.center_pitch_deg: float = 0.0
        self.center_iris_x: float = 0.50
        self.center_iris_y: float = 0.50
        self.left_rel_yaw_deg: float | None = None
        self.left_rel_iris_x: float | None = None
        self.right_rel_yaw_deg: float | None = None
        self.up_rel_pitch_deg: float | None = None
        self.up_rel_iris_y: float | None = None
        self.down_rel_pitch_deg: float | None = None

        self.completed: bool = False
        self.skipped: bool = False
        self.profile: CalibrationProfile | None = None
        self.lock_event_seq: int = 0
        self.reject_hint: str = ""
        self.last_yaw_deg: float | None = None
        self.last_pitch_deg: float | None = None

    @property
    def stage(self) -> str:
        if self.completed:
            return "done"
        return self.stages[self.stage_index]

    def _current_hold_req(self) -> float:
        if self.stage == "face_scan":
            return self.face_scan_hold_s
        if self.stage == "position":
            return self.position_hold_s
        return self.hold_required_s

    def _stage_prompt(self) -> tuple[str, str]:
        deg = int(round(self.target_yaw_deg))
        p_deg = int(round(self.target_pitch_deg))
        n = self.total_points
        st = self.stage
        if self._pending_advance:
            if st == "face_scan":
                return ("Face Geometry Locked", "Starting 5-point eye fixation...")
            lbl = _X_LAYOUT_TARGETS.get(st, (0.5, 0.5, st.upper()))[2].title()
            return (f"{lbl} Locked", "Moving to next target...")
        if st == "face_scan":
            return ("Stage 1: Face Biometric Scan", "Center head inside outline and hold steady (~1.5 s)")
        if st == "position":
            return ("Position head & shoulders inside outline", "Stay centered at comfortable distance - hold steady")
        if self.mode == "two_stage_5pt" and st in _X_LAYOUT_TARGETS:
            idx_map = {"center": 1, "top_left": 2, "top_right": 3, "bottom_left": 4, "bottom_right": 5}
            step_i = idx_map[st]
            lbl = _X_LAYOUT_TARGETS[st][2].title()
            return (
                f"Look at the {lbl} dot",
                f"Stage 2 ({step_i}/{n}): Hold eyes steady on the dot · Space or click to capture",
            )
        if st == "center":
            return ("Look at the Center dot", f"Step 1/{n}: Fixate on center target ({self.hold_required_s:.1f} s)")
        if st == "left":
            return ("Look at the Left dot", f"Step 2/{n}: Look directly at left edge dot (-{deg} deg)")
        if st == "right":
            return ("Look at the Right dot", f"Step 3/{n}: Look directly at right edge dot (+{deg} deg)")
        if st == "up":
            return ("Look at the Top dot", f"Step 4/{n}: Look directly at top edge dot (-{p_deg} deg)")
        if st == "down":
            return ("Look at the Bottom dot", f"Step 5/{n}: Look directly at bottom edge dot (+{p_deg} deg)")
        if self.skipped:
            return ("Calibration skipped", "Proceeding in uncalibrated mode (logged)")
        if self.profile and self.profile.has_affine_x:
            if self.profile.has_affine_y and self.profile.affine_err_x_pct is not None and self.profile.affine_err_y_pct is not None:
                return ("2D Eye Gaze Calibrated", f"5-Point Affine Verified (X {self.profile.affine_err_x_pct:.1f}% / Y {self.profile.affine_err_y_pct:.1f}%)")
            err = f" · X Err {self.profile.affine_err_x_pct:.1f}%" if self.profile.affine_err_x_pct is not None else ""
            return ("Eye Gaze Calibrated", f"Horizontal Affine + Head Pitch Verified{err}")
        if self.profile and self.profile.vertical_verified:
            rms = f" · RMS {self.profile.calibration_rms_deg:.1f}°" if self.profile.calibration_rms_deg is not None else ""
            return ("5-Point 2D Calibration Verified", f"Locked H (+/-{deg}°) & V (+/-{p_deg}°){rms}")
        return ("Calibration verified", f"Head angles locked (+/-{deg} deg)")

    def _is_gaze_steady(self) -> tuple[bool, str]:
        if len(self._stability_buf) < 3:
            return True, ""
        ixs = [o.iris_x for o in self._stability_buf]
        iys = [o.iris_y for o in self._stability_buf]
        yaws = [o.yaw_deg for o in self._stability_buf]
        if float(np.std(ixs)) > 0.038 or float(np.std(iys)) > 0.048 or float(np.std(yaws)) > 3.2:
            return False, "Hold eyes steady on the dot..."
        return True, ""

    def _is_aligned_two_stage(
        self,
        obs: GazeFrameObservation,
        face_box: dict[str, float] | None = None,
    ) -> tuple[bool, float, str]:
        st = self.stage
        if st == "face_scan":
            if face_box is not None:
                ok_pos, hint = evaluate_face_position(face_box, obs.yaw_deg)
            else:
                ok_pos = abs(obs.yaw_deg) <= 14.0
                hint = "" if ok_pos else "Face the camera directly"
            self.face_in_frame = ok_pos
            if not ok_pos:
                return False, obs.yaw_deg, hint
            if len(self._stability_buf) >= 3 and float(np.std([o.yaw_deg for o in self._stability_buf])) > 3.5:
                return False, obs.yaw_deg, "Hold head still for biometric scan..."
            return True, obs.yaw_deg, ""

        rel_yaw = obs.yaw_deg - self.center_yaw_deg
        rel_pitch = obs.pitch_deg - self.center_pitch_deg
        rel_ix = obs.iris_x - self.center_iris_x

        if st == "center":
            if abs(rel_yaw) > 13.0 or abs(rel_pitch) > 14.0:
                return False, rel_yaw, "Look straight at the Center dot"
            steady, shint = self._is_gaze_steady()
            if not steady:
                return False, rel_yaw, shint
            return True, rel_yaw, ""

        # Corner fixation gate: require real gaze shift away from center in target L/R direction + steady hold
        want_left = st in ("top_left", "bottom_left")
        lbl = _X_LAYOUT_TARGETS[st][2].title()
        if want_left:
            shifted_right = (rel_ix >= 0.035 and rel_yaw >= 3.0) or rel_yaw >= 6.0 or rel_ix >= 0.055
            if shifted_right:
                return False, rel_yaw, f"Look toward the {lbl} dot (left side)"
            shifted_left = rel_ix <= -0.040 or rel_yaw <= -4.5 or (rel_ix <= -0.025 and rel_yaw <= -2.5)
            if not shifted_left:
                return False, rel_yaw, f"Move eyes toward the {lbl} dot"
        else:
            shifted_left = (rel_ix <= -0.035 and rel_yaw <= -3.0) or rel_yaw <= -6.0 or rel_ix <= -0.055
            if shifted_left:
                return False, rel_yaw, f"Look toward the {lbl} dot (right side)"
            shifted_right = rel_ix >= 0.040 or rel_yaw >= 4.5 or (rel_ix >= 0.025 and rel_yaw >= 2.5)
            if not shifted_right:
                return False, rel_yaw, f"Move eyes toward the {lbl} dot"

        if abs(rel_yaw) > 38.0:
            return False, rel_yaw, "Keep face visible to camera"

        # Relative Top-vs-Bottom vertical gate: bottom corners must drop below their matching top corner
        if st in ("bottom_left", "bottom_right"):
            top_key = "top_left" if st == "bottom_left" else "top_right"
            if top_key in self._top_ref:
                ref_iy, ref_pitch = self._top_ref[top_key]
                d_iy_down = obs.iris_y - ref_iy
                # MediaPipe OpenGL +Y=up: looking lower produces more negative pitch
                d_pitch_down = -(obs.pitch_deg - ref_pitch)
                dropped = d_iy_down >= 0.015 or d_pitch_down >= 2.5 or (d_iy_down >= 0.008 and d_pitch_down >= 1.5)
                if not dropped:
                    return False, rel_yaw, f"Look lower at the {lbl} dot"

        steady, shint = self._is_gaze_steady()
        if not steady:
            return False, rel_yaw, shint
        return True, rel_yaw, ""

    def _is_aligned(
        self,
        obs: GazeFrameObservation,
        face_box: dict[str, float] | None = None,
    ) -> tuple[bool, float, str]:
        if self.mode == "two_stage_5pt":
            return self._is_aligned_two_stage(obs, face_box=face_box)

        st = self.stage
        if st == "position":
            ok_pos, hint = evaluate_face_position(face_box, obs.yaw_deg)
            self.face_in_frame = ok_pos
            return ok_pos, obs.yaw_deg, "" if ok_pos else hint

        if st == "center":
            aligned = abs(obs.yaw_deg) <= 14.0
            hint = "" if aligned else "Face the camera directly"
            return aligned, obs.yaw_deg, hint

        if st in ("up", "down"):
            rel_p = obs.pitch_deg - self.center_pitch_deg
            rel_iy = obs.iris_y - self.center_iris_y
            min_p = max(4.5, 0.45 * self.target_pitch_deg)
            max_p = self.target_pitch_deg + 20.0
            pitch_ok = abs(rel_p) >= min_p
            iris_ok = abs(rel_iy) >= 0.040
            if st == "down":
                same_p = (
                    self.up_rel_pitch_deg is not None
                    and abs(self.up_rel_pitch_deg) >= min_p
                    and pitch_ok
                    and (rel_p * self.up_rel_pitch_deg) >= 0.0
                )
                opp_i = self.up_rel_iris_y is not None and abs(rel_iy) >= 0.035 and (rel_iy * self.up_rel_iris_y) < 0.0
                same_i = (
                    self.up_rel_iris_y is not None
                    and abs(self.up_rel_iris_y) >= 0.035
                    and abs(rel_iy) >= 0.035
                    and (rel_iy * self.up_rel_iris_y) >= 0.0
                )
                opp_p = self.up_rel_pitch_deg is not None and pitch_ok and (rel_p * self.up_rel_pitch_deg) < 0.0
                if (same_p and not opp_i) or (same_i and not opp_p):
                    return False, rel_p, "Look to the opposite vertical dot (bottom)"
            if not (pitch_ok or iris_ok):
                return False, rel_p, f"Look directly at the {'top' if st == 'up' else 'bottom'} target dot"
            if abs(rel_p) > max_p:
                return False, rel_p, "Keep face visible to camera"
            return True, rel_p, ""

        rel = obs.yaw_deg - self.center_yaw_deg
        rel_ix = obs.iris_x - self.center_iris_x
        min_turn = max(5.0, 0.45 * self.target_yaw_deg) if self.include_vertical else max(6.0, 0.55 * self.target_yaw_deg)
        max_turn = self.target_yaw_deg + 18.0
        yaw_ok = abs(rel) >= min_turn
        iris_ok = self.include_vertical and abs(rel_ix) >= 0.060

        if st == "right":
            same_y = self.left_rel_yaw_deg is not None and abs(self.left_rel_yaw_deg) >= min_turn and yaw_ok and (rel * self.left_rel_yaw_deg) >= 0.0
            opp_i = self.include_vertical and self.left_rel_iris_x is not None and abs(rel_ix) >= 0.045 and (rel_ix * self.left_rel_iris_x) < 0.0
            same_i = self.include_vertical and self.left_rel_iris_x is not None and abs(self.left_rel_iris_x) >= 0.045 and abs(rel_ix) >= 0.045 and (rel_ix * self.left_rel_iris_x) >= 0.0
            opp_y = self.left_rel_yaw_deg is not None and yaw_ok and (rel * self.left_rel_yaw_deg) < 0.0
            if (not self.include_vertical and self.left_rel_yaw_deg is not None and (rel * self.left_rel_yaw_deg) >= 0.0 and yaw_ok) or (same_y and not opp_i) or (same_i and not opp_y):
                return False, rel, "Turn to the opposite side (right dot)"
        if not (yaw_ok or iris_ok):
            return False, rel, f"Look directly at the {st} target dot" if self.include_vertical else f"Turn head slightly further toward {st}"
        if abs(rel) > max_turn:
            return False, rel, "Keep face visible to camera"
        return True, rel, ""

    def _commit_two_stage_locked(self, captured: list[GazeFrameObservation], now_s: float) -> None:
        st = self.stage
        self.lock_event_seq += 1
        self.reject_hint = ""
        self.hold_started_s = None
        self.misalign_started_s = None
        self.stage_buffer.clear()

        if st == "face_scan":
            self.face_scan_obs = list(captured)
            self.position_verified = True
            self.center_yaw_deg = float(np.median([o.yaw_deg for o in captured]))
            self.center_pitch_deg = float(np.median([o.pitch_deg for o in captured]))
            self.center_iris_x = float(np.median([o.iris_x for o in captured]))
            self.center_iris_y = float(np.median([o.iris_y for o in captured]))
        elif st in _X_LAYOUT_TARGETS:
            tx, ty, _ = _X_LAYOUT_TARGETS[st]
            self._point_samples[st] = ((tx, ty), list(captured))
            if st == "center":
                self.center_obs = list(captured)
                self.center_yaw_deg = float(np.median([o.yaw_deg for o in captured]))
                self.center_pitch_deg = float(np.median([o.pitch_deg for o in captured]))
                self.center_iris_x = float(np.median([o.iris_x for o in captured]))
                self.center_iris_y = float(np.median([o.iris_y for o in captured]))
            elif st in ("top_left", "top_right"):
                self._top_ref[st] = (
                    float(np.median([o.iris_y for o in captured])),
                    float(np.median([o.pitch_deg for o in captured])),
                )

        is_last = self.stage_index >= (len(self.stages) - 1)
        if is_last:
            self.profile = fit_affine_2d_calibration(
                self._point_samples,
                face_scan_obs=self.face_scan_obs or None,
                target_yaw_deg=self.target_yaw_deg,
                target_pitch_deg=self.target_pitch_deg,
            )
            self._pending_complete = True
        self._pending_advance = True
        if self.lock_flash_s > 0.0:
            self._lock_flash_until_s = now_s + self.lock_flash_s
        else:
            self._finish_pending_advance(now_s)

    def _finish_pending_advance(self, now_s: float) -> None:
        self._pending_advance = False
        self._lock_flash_until_s = None
        self.stage_buffer.clear()
        self._stability_buf.clear()
        self._stage_recent_obs.clear()
        self.hold_started_s = None
        self.misalign_started_s = None
        self.stage_started_s = now_s
        if self._pending_complete:
            self._pending_complete = False
            self.completed = True
        else:
            self.stage_index += 1

    def capture_now(self, now_s: float | None = None) -> tuple[bool, str]:
        """Instant operator capture (Spacebar / click dot) during Stage 2 for toddlers (ages 2-6)."""
        now = time.monotonic() if now_s is None else now_s
        if self.completed or self.mode != "two_stage_5pt":
            return False, "Manual dot capture is only active during Stage 2 fixation."
        if self._pending_advance:
            return False, "Current point is already locked."
        if self.stage == "face_scan":
            if len(self._stage_recent_obs) < 1:
                return False, "No face detected yet - position face inside outline."
            samples = list(self.stage_buffer) if len(self.stage_buffer) >= 3 else list(self._stage_recent_obs)
            self._commit_two_stage_locked(samples, now)
            return True, "Face scan locked manually."
        samples = list(self.stage_buffer) if len(self.stage_buffer) >= 3 else list(self._stage_recent_obs)
        if not samples:
            return False, "No face detected - cannot capture point yet."
        self._commit_two_stage_locked(samples, now)
        return True, f"Captured {self.stage} manually."

    def skip(self) -> CalibrationProfile:
        """Mark calibration skipped (child refused) and return uncalibrated profile."""
        self.completed = True
        self.skipped = True
        self.profile = CalibrationProfile(
            calibrated=False,
            target_yaw_deg=self.target_yaw_deg,
            target_pitch_deg=self.target_pitch_deg,
            degree_verified=False,
            vertical_verified=False,
            calib_points=self.total_points,
        )
        return self.profile

    def update(
        self,
        obs: GazeFrameObservation | None,
        now_s: float,
        *,
        face_box: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Advance state machine with latest live gaze observation and face bounding box."""
        if self.stage_started_s is None:
            self.stage_started_s = now_s

        if self.completed:
            return self.snapshot(now_s)

        if self._pending_advance:
            if self._lock_flash_until_s is None or now_s >= self._lock_flash_until_s:
                self._finish_pending_advance(now_s)
            return self.snapshot(now_s)

        if self.auto_skip_timeout_s is not None and (now_s - self.stage_started_s) >= self.auto_skip_timeout_s:
            self.skip()
            return self.snapshot(now_s)

        if obs is None:
            self.hold_started_s = None
            self.misalign_started_s = None
            self.stage_buffer.clear()
            self._stability_buf.clear()
            self.face_in_frame = False
            self.reject_hint = "No face detected: position face inside the guide"
            return self.snapshot(now_s)

        self.last_yaw_deg = float(obs.yaw_deg)
        self.last_pitch_deg = float(obs.pitch_deg)
        if face_box is not None:
            self.face_in_frame, _ = evaluate_face_position(face_box, obs.yaw_deg)

        if self.mode == "two_stage_5pt":
            # Exclude eye blinks (EAR < 0.14) from Stage 1/2 buffers without breaking an active steady hold
            if obs.is_blink:
                return self.snapshot(now_s)
            self._stability_buf.append(obs)
            self._stage_recent_obs.append(obs)
            st = self.stage
            # Post-move saccade settle time so eyes and head land on the new corner before sampling
            if st != "face_scan" and (now_s - self.stage_started_s) < self.settle_delay_s:
                self.hold_started_s = None
                self.stage_buffer.clear()
                self.reject_hint = f"Look at the {_X_LAYOUT_TARGETS[st][2].title()} dot..."
                return self.snapshot(now_s)

            aligned, _rel_val, hint = self._is_aligned_two_stage(obs, face_box=face_box)
            self.reject_hint = hint
            if not aligned:
                if st == "face_scan":
                    # Zero grace lag on Stage 1: leaving the outline resets scan immediately
                    self.hold_started_s = None
                    self.misalign_started_s = None
                    self.stage_buffer.clear()
                elif self.hold_started_s is not None:
                    if self.misalign_started_s is None:
                        self.misalign_started_s = now_s
                    # Brief 0.18 s blink grace for Stage 2 fixation dots only
                    if (now_s - self.misalign_started_s) >= 0.18:
                        self.hold_started_s = None
                        self.misalign_started_s = None
                        self.stage_buffer.clear()
                return self.snapshot(now_s)

            self.misalign_started_s = None
            if self.hold_started_s is None:
                self.hold_started_s = now_s
            self.stage_buffer.append(obs)

            held_s = now_s - self.hold_started_s
            req_s = self._current_hold_req()
            if held_s >= req_s and len(self.stage_buffer) >= 3:
                self._commit_two_stage_locked(list(self.stage_buffer), now_s)
            return self.snapshot(now_s)

        aligned, _rel_val, hint = self._is_aligned(obs, face_box=face_box)
        self.reject_hint = hint

        if not aligned:
            self.hold_started_s = None
            self.stage_buffer.clear()
            return self.snapshot(now_s)

        if self.hold_started_s is None:
            self.hold_started_s = now_s
        self.stage_buffer.append(obs)

        held_s = now_s - self.hold_started_s
        req_s = self._current_hold_req()
        if held_s >= req_s and len(self.stage_buffer) >= 3:
            st = self.stage
            if st == "position":
                self.position_verified = True
                self.stage_buffer.clear()
                self.hold_started_s = None
                self.stage_started_s = now_s
                self.lock_event_seq += 1
                self.reject_hint = ""
                self.stage_index += 1
                return self.snapshot(now_s)

            other_yaw = self.left_rel_yaw_deg if st == "right" else None
            other_pitch = self.up_rel_pitch_deg if st == "down" else None
            other_iris = (
                self.left_rel_iris_x
                if st == "right"
                else (self.up_rel_iris_y if st == "down" else None)
            )
            ok, meas_deg, fb_msg = verify_calibration_step(
                st,
                self.stage_buffer,
                center_yaw_deg=self.center_yaw_deg,
                target_yaw_deg=self.target_yaw_deg,
                other_side_rel_yaw_deg=other_yaw,
                center_pitch_deg=self.center_pitch_deg,
                target_pitch_deg=self.target_pitch_deg,
                other_side_rel_pitch_deg=other_pitch,
                center_iris_x=self.center_iris_x,
                center_iris_y=self.center_iris_y,
                other_side_rel_iris=other_iris,
                allow_iris_only=self.include_vertical,
            )
            if ok:
                captured = list(self.stage_buffer)
                self.stage_buffer.clear()
                self.hold_started_s = None
                self.stage_started_s = now_s
                self.lock_event_seq += 1
                self.reject_hint = ""
                if st == "center":
                    self.center_obs = captured
                    self.center_yaw_deg = float(meas_deg)
                    self.center_pitch_deg = float(np.median([o.pitch_deg for o in captured]))
                    self.center_iris_x = float(np.median([o.iris_x for o in captured]))
                    self.center_iris_y = float(np.median([o.iris_y for o in captured]))
                    self.stage_index += 1
                elif st == "left":
                    self.left_obs = captured
                    self.left_rel_yaw_deg = float(meas_deg)
                    self.left_rel_iris_x = float(np.median([o.iris_x for o in captured])) - self.center_iris_x
                    self.stage_index += 1
                elif st == "right":
                    self.right_obs = captured
                    self.right_rel_yaw_deg = float(meas_deg)
                    if self.include_vertical:
                        self.stage_index += 1
                    else:
                        self.profile = calibrate_from_observations(
                            self.center_obs,
                            self.left_obs,
                            self.right_obs,
                            target_yaw_deg=self.target_yaw_deg,
                            allow_iris_only=False,
                        )
                        self.completed = True
                elif st == "up":
                    self.up_obs = captured
                    self.up_rel_pitch_deg = float(meas_deg)
                    self.up_rel_iris_y = float(np.median([o.iris_y for o in captured])) - self.center_iris_y
                    self.stage_index += 1
                else:
                    self.down_obs = captured
                    self.down_rel_pitch_deg = float(meas_deg)
                    self.profile = calibrate_from_observations(
                        self.center_obs,
                        self.left_obs,
                        self.right_obs,
                        up_obs=self.up_obs,
                        down_obs=self.down_obs,
                        target_yaw_deg=self.target_yaw_deg,
                        target_pitch_deg=self.target_pitch_deg,
                        allow_iris_only=True,
                    )
                    self.completed = True
            else:
                self.hold_started_s = None
                self.stage_buffer.clear()
                self.reject_hint = fb_msg

        return self.snapshot(now_s)

    def snapshot(self, now_s: float | None = None) -> dict[str, Any]:
        """Serialize current calibration status for Stage 1 face scan & Stage 2 X-layout fixation target."""
        now = time.monotonic() if now_s is None else now_s
        headline, detail = self._stage_prompt()
        hold_prog = 0.0
        if self.completed or self._pending_advance:
            hold_prog = 1.0
        elif self.hold_started_s is not None:
            hold_prog = max(0.0, min(1.0, (now - self.hold_started_s) / self._current_hold_req()))

        rel_yaw = (
            (self.last_yaw_deg - self.center_yaw_deg)
            if (self.last_yaw_deg is not None and self.stage not in ("position", "face_scan", "center"))
            else (self.last_yaw_deg if self.last_yaw_deg is not None else 0.0)
        )
        rel_pitch = (
            (self.last_pitch_deg - self.center_pitch_deg)
            if (self.last_pitch_deg is not None and self.stage not in ("position", "face_scan", "center"))
            else (self.last_pitch_deg if self.last_pitch_deg is not None else 0.0)
        )
        target_signed = (
            0.0
            if self.stage in ("position", "face_scan", "center")
            else (
                -self.target_yaw_deg
                if self.stage in ("left", "top_left", "bottom_left")
                else (
                    self.target_yaw_deg
                    if self.stage in ("right", "top_right", "bottom_right")
                    else (-self.target_pitch_deg if self.stage == "up" else self.target_pitch_deg)
                )
            )
        )
        if self.mode == "legacy":
            if self.stage == "right" and self.left_rel_yaw_deg is not None and abs(self.left_rel_yaw_deg) >= 5.0:
                target_signed = -math.copysign(self.target_yaw_deg, self.left_rel_yaw_deg)
            elif self.stage == "down" and self.up_rel_pitch_deg is not None and abs(self.up_rel_pitch_deg) >= 4.5:
                target_signed = -math.copysign(self.target_pitch_deg, self.up_rel_pitch_deg)

        timeout_rem: float | None = None
        if self.auto_skip_timeout_s is not None and self.stage_started_s is not None and not self.completed:
            timeout_rem = max(0.0, round(self.auto_skip_timeout_s - (now - self.stage_started_s), 1))

        if self.mode == "two_stage_5pt":
            step_num = {
                "face_scan": 0,
                "center": 1,
                "top_left": 2,
                "top_right": 3,
                "bottom_left": 4,
                "bottom_right": 5,
                "done": 5,
            }.get(self.stage, 0)
            t_info = _X_LAYOUT_TARGETS.get(self.stage)
            target_xy = (t_info[0], t_info[1]) if t_info else None
            target_lbl = t_info[2] if t_info else ""
            calib_phase = "face_scan" if self.stage == "face_scan" else ("done" if self.completed else "fixation")
        else:
            step_num = {
                "position": 0,
                "center": 1,
                "left": 2,
                "right": 3,
                "up": 4,
                "down": 5,
                "done": self.total_points,
            }.get(self.stage, 0)
            target_xy = {
                "center": (0.50, 0.50),
                "left": (0.10, 0.50),
                "right": (0.90, 0.50),
                "up": (0.50, 0.16),
                "down": (0.50, 0.80),
            }.get(self.stage)
            target_lbl = self.stage.upper() if target_xy else ""
            calib_phase = "face_scan" if self.stage == "position" else ("done" if self.completed else "fixation")

        return {
            "active": not self.completed,
            "calib_mode": self.mode,
            "calib_phase": calib_phase,
            "stage": self.stage,
            "stage_index": step_num,
            "total_steps": self.total_points,
            "axis": "vertical" if self.stage in ("up", "down") else "horizontal",
            "target_screen_x": target_xy[0] if target_xy else None,
            "target_screen_y": target_xy[1] if target_xy else None,
            "target_label": target_lbl,
            "headline": headline,
            "detail": (detail if self._pending_advance else (self.reject_hint or detail)),
            "target_yaw_deg": round(self.target_yaw_deg, 1),
            "target_pitch_deg": round(self.target_pitch_deg, 1),
            "target_signed_deg": round(target_signed, 1),
            "live_yaw_deg": round(self.last_yaw_deg, 1) if self.last_yaw_deg is not None else None,
            "live_pitch_deg": round(self.last_pitch_deg, 1) if self.last_pitch_deg is not None else None,
            "rel_yaw_deg": round(rel_yaw, 1),
            "rel_pitch_deg": round(rel_pitch, 1),
            "aligned": (self.hold_started_s is not None) or self._pending_advance,
            "just_locked": self._pending_advance,
            "can_manual_capture": (
                self.mode == "two_stage_5pt"
                and not self.completed
                and not self._pending_advance
                and self.stage != "face_scan"
                and len(self._stage_recent_obs) > 0
            ),
            "hold_progress": round(hold_prog, 3),
            "position_verified": self.position_verified,
            "face_in_frame": self.face_in_frame,
            "completed": self.completed,
            "skipped": self.skipped,
            "degree_verified": bool(self.profile.degree_verified) if self.profile else False,
            "vertical_verified": bool(self.profile.vertical_verified) if self.profile else False,
            "affine_fitted": bool(self.profile.has_affine_model) if self.profile else False,
            "affine_y_fitted": bool(self.profile.has_affine_y) if self.profile else False,
            "affine_err_x_pct": self.profile.affine_err_x_pct if self.profile else None,
            "affine_err_y_pct": self.profile.affine_err_y_pct if self.profile else None,
            "affine_reproj_err_pct": self.profile.affine_reproj_err_pct if self.profile else None,
            "calib_points": self.profile.calib_points if self.profile else self.total_points,
            "calibration_rms_deg": self.profile.calibration_rms_deg if self.profile else None,
            "locked": {
                "position": self.position_verified,
                "center": len(self.center_obs) > 0 or ("center" in self._point_samples),
                "left": len(self.left_obs) > 0 or ("top_left" in self._point_samples and "bottom_left" in self._point_samples),
                "right": len(self.right_obs) > 0 or ("top_right" in self._point_samples and "bottom_right" in self._point_samples),
                "up": len(self.up_obs) > 0 or ("top_left" in self._point_samples and "top_right" in self._point_samples),
                "down": len(self.down_obs) > 0 or ("bottom_left" in self._point_samples and "bottom_right" in self._point_samples),
                "top_left": "top_left" in self._point_samples,
                "top_right": "top_right" in self._point_samples,
                "bottom_left": "bottom_left" in self._point_samples,
                "bottom_right": "bottom_right" in self._point_samples,
            },
            "lock_event_seq": self.lock_event_seq,
            "timeout_remaining_s": timeout_rem,
        }


def _gaze_arrow_vector(
    gaze_obs: GazeFrameObservation,
    prof: CalibrationProfile,
    ray_len: float,
) -> tuple[float, float]:
    """Compute responsive pupil gaze arrow vector (gx, gy) in pixels from calibrated 2D gaze or neural ocular offset."""
    if prof.has_affine_x:
        pred = prof.predict_screen_xy(
            gaze_obs.iris_x, gaze_obs.iris_y, gaze_obs.yaw_deg, gaze_obs.pitch_deg
        )
        if pred is not None:
            sx, sy = pred
            gx = max(-1.35, min(1.35, (sx - 0.5) * 2.0)) * ray_len
            gy = max(-1.35, min(1.35, (sy - 0.5) * 2.0)) * ray_len
            return gx, gy

    rel_yaw_rad = math.radians(float(gaze_obs.yaw_deg) - float(prof.yaw_offset_deg))
    rel_pitch_rad = math.radians(float(gaze_obs.pitch_deg) - float(prof.pitch_offset_deg))
    ocular_x = (float(gaze_obs.iris_x) - float(prof.center_iris_x)) / 0.14
    ocular_y = (float(gaze_obs.iris_y) - float(prof.center_iris_y)) / 0.12
    gx = max(-1.30, min(1.30, 0.72 * ocular_x + 0.55 * math.sin(rel_yaw_rad) * 2.2)) * ray_len
    # MediaPipe OpenGL +Y=up -> negate sin(rel_pitch) to match OpenCV image +Y=down
    gy = max(-1.30, min(1.30, 0.72 * ocular_y - 0.55 * math.sin(rel_pitch_rad) * 2.2)) * ray_len
    return gx, gy


def _draw_clean_landmarks(
    frame_bgr: np.ndarray,
    *,
    mode: str,
    pose_points: dict[str, tuple[float, float]] | None = None,
    face_landmarks: Any = None,
    gaze_obs: GazeFrameObservation | None = None,
    gaze_profile: CalibrationProfile | None = None,
    on_screen: bool | None = None,
    calibrating: bool = False,
    in_place: bool = False,
) -> np.ndarray:
    """Draw degree-level anti-aliased ocular gaze vectors, eye contours, iris rings, and pose skeleton."""
    if not face_landmarks and not pose_points:
        return frame_bgr
    out = frame_bgr if in_place else frame_bgr.copy()
    h, w = out.shape[:2]

    if mode == "gaze" and face_landmarks:
        is_on = True if on_screen is None else bool(on_screen)
        # During calibration draw calm cyan/white iris tracking rings instead of red uncalibrated error arrows
        if calibrating:
            primary_bgr = (255, 220, 96)
            contour_bgr = (232, 236, 244)
        else:
            primary_bgr = (88, 209, 48) if is_on else (58, 69, 255)
            contour_bgr = (140, 230, 110) if is_on else (110, 120, 255)

        n_lms = len(face_landmarks)

        # 1. Left & Right Eye Eyelid Contours
        for edges in (_LEFT_EYE_EDGES, _RIGHT_EYE_EDGES):
            for a, b in edges:
                if a < n_lms and b < n_lms:
                    p1 = (int(face_landmarks[a].x * w), int(face_landmarks[a].y * h))
                    p2 = (int(face_landmarks[b].x * w), int(face_landmarks[b].y * h))
                    cv2.line(out, p1, p2, contour_bgr, 1, lineType=cv2.LINE_AA)

        # 2. Iris Boundary Rings
        for edges in (_LEFT_IRIS_EDGES, _RIGHT_IRIS_EDGES):
            for a, b in edges:
                if a < n_lms and b < n_lms:
                    p1 = (int(face_landmarks[a].x * w), int(face_landmarks[a].y * h))
                    p2 = (int(face_landmarks[b].x * w), int(face_landmarks[b].y * h))
                    cv2.line(out, p1, p2, primary_bgr, 2, lineType=cv2.LINE_AA)

        # 3. 3D Gaze Vector Rays from both pupils (omitted during calibration so uncalibrated arrows never distract)
        prof = gaze_profile or CalibrationProfile()
        if gaze_obs is not None and not calibrating:
            rel_yaw_rad = math.radians(float(gaze_obs.yaw_deg) - float(prof.yaw_offset_deg))
            rel_pitch_rad = math.radians(float(gaze_obs.pitch_deg) - float(prof.pitch_offset_deg))
            ray_len = max(46.0, min(80.0, w * 0.095))
            gx, gy = _gaze_arrow_vector(gaze_obs, prof, ray_len)

            for idx in (468, 473):
                if idx < n_lms:
                    lm = face_landmarks[idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(out, (cx, cy), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                    tx, ty = int(cx + gx), int(cy + gy)
                    cv2.arrowedLine(
                        out,
                        (cx, cy),
                        (tx, ty),
                        primary_bgr,
                        2,
                        line_type=cv2.LINE_AA,
                        tipLength=0.28,
                    )

            # Subtle 3D head-pose orientation normal vector from nose tip (landmark 1)
            if n_lms > 1:
                nose = face_landmarks[1]
                nx, ny = int(nose.x * w), int(nose.y * h)
                head_len = max(42.0, min(72.0, w * 0.085))
                hx = int(nx + math.sin(rel_yaw_rad) * head_len)
                hy = int(ny - math.sin(rel_pitch_rad) * head_len)
                cv2.circle(out, (nx, ny), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                cv2.arrowedLine(
                    out,
                    (nx, ny),
                    (hx, hy),
                    (255, 255, 255),
                    1,
                    line_type=cv2.LINE_AA,
                    tipLength=0.26,
                )
        else:
            for idx in (468, 473):
                if idx < n_lms:
                    lm = face_landmarks[idx]
                    cv2.circle(out, (int(lm.x * w), int(lm.y * h)), 3, primary_bgr, -1, lineType=cv2.LINE_AA)
        return out

    if mode in ("stimming", "balance") and pose_points:
        for a, b in _POSE_CONNECTIONS:
            if a in pose_points and b in pose_points:
                p1 = (int(pose_points[a][0] * w), int(pose_points[a][1] * h))
                p2 = (int(pose_points[b][0] * w), int(pose_points[b][1] * h))
                cv2.line(out, p1, p2, (88, 209, 48), 2, lineType=cv2.LINE_AA)
        for name, (px, py) in pose_points.items():
            color = (255, 255, 255) if "wrist" in name or "ankle" in name else (88, 209, 48)
            cv2.circle(out, (int(px * w), int(py * h)), 4, color, -1, lineType=cv2.LINE_AA)
    return out


def _estimate_live_risk(
    mode: str,
    gaze_window: deque[int],
    pose_window: deque[PoseFrame],
) -> float | None:
    """Compute instantaneous live risk [0, 100] from active tracker so the speedometer moves smoothly."""
    if mode == "gaze":
        if not gaze_window:
            return None
        return round(max(0.0, min(100.0, (1.0 - sum(gaze_window) / float(len(gaze_window))) * 100.0)), 1)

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
            deltas = [
                math.hypot(p2[k][0] - p1[k][0], p2[k][1] - p1[k][1]) / sw
                for k in ("left_wrist", "right_wrist", "nose")
                if k in p1 and k in p2
            ]
            valid = [d for d in deltas if d < 0.75]
            if valid:
                speeds.append(max(valid))
        if not speeds:
            return None
        return round(max(0.0, min(100.0, (float(np.mean(speeds)) / 0.14) * 100.0)), 1)

    if mode == "balance":
        if len(pose_window) < 4:
            return None
        hip_xs: list[float] = []
        torso_hs: list[float] = []
        tilts_deg: list[float] = []
        for f in pose_window:
            pts = f.points
            ls, rs = pts.get("left_shoulder"), pts.get("right_shoulder")
            lh, rh = pts.get("left_hip"), pts.get("right_hip")
            if ls is None or rs is None or lh is None or rh is None:
                continue
            hip_x = 0.5 * (lh[0] + rh[0])
            hip_y = 0.5 * (lh[1] + rh[1])
            sh_x = 0.5 * (ls[0] + rs[0])
            sh_y = 0.5 * (ls[1] + rs[1])
            torso_h = abs(hip_y - sh_y)
            if torso_h < 0.06:
                continue
            hip_xs.append(hip_x)
            torso_hs.append(torso_h)
            sw_x = abs(ls[0] - rs[0])
            if sw_x >= 0.30 * torso_h:
                # Frontal view: shoulder line tilt relative to horizontal
                tilts_deg.append(abs(math.degrees(math.atan2(ls[1] - rs[1], sw_x))))
            else:
                # Side-angle view: sagittal trunk lean relative to vertical torso axis
                tilts_deg.append(abs(math.degrees(math.atan2(sh_x - hip_x, torso_h))))
        if len(hip_xs) < 4:
            return None
        xs_arr = np.asarray(hip_xs, dtype=np.float64)
        idx_arr = np.arange(len(xs_arr), dtype=np.float64)
        t_c = idx_arr - float(np.mean(idx_arr))
        denom = float(np.dot(t_c, t_c))
        slope = float(np.dot(t_c, xs_arr - float(np.mean(xs_arr)))) / denom if denom > 1e-9 else 0.0
        baseline = float(np.mean(xs_arr)) + slope * t_c
        med_torso_h = max(0.08, float(np.median(torso_hs)))
        sway_std_norm = float(np.std((xs_arr - baseline) / med_torso_h))
        mean_tilt = float(np.mean(tilts_deg)) if tilts_deg else 0.0
        sway_score = 100.0 * min(1.0, sway_std_norm / 0.22)
        tilt_score = 100.0 * min(1.0, mean_tilt / 15.0)
        return round(max(0.0, min(100.0, 0.65 * sway_score + 0.35 * tilt_score)), 1)

    return None


class _CleanDetectorManager:
    """Warm-cached MediaPipe FaceLandmarker + PoseLandmarker manager for instant switching."""

    def __init__(self) -> None:
        self._detectors: dict[str, Any] = {}
        self._last_ts_ms: dict[str, int] = {"gaze": 0, "pose": 0, "pose2": 0}
        self._lock = threading.Lock()

    def next_ts(self, kind: Literal["gaze", "pose", "pose2"]) -> int:
        now_ms = int(time.monotonic() * 1000.0)
        ts = max(self._last_ts_ms[kind] + 1, now_ms)
        self._last_ts_ms[kind] = ts
        return ts

    def ensure(self, kind: Literal["gaze", "pose", "pose2"], cfg: AppConfig) -> Any:
        with self._lock:
            if kind in self._detectors and self._detectors[kind] is not None:
                return self._detectors[kind]
            if kind == "gaze":
                opts = vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(cfg.models.face_landmarker_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                )
                self._detectors[kind] = vision.FaceLandmarker.create_from_options(opts)
            else:
                opts = vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(cfg.models.pose_landmarker_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                )
                self._detectors[kind] = vision.PoseLandmarker.create_from_options(opts)
            self._last_ts_ms[kind] = int(time.monotonic() * 1000.0)
            return self._detectors[kind]

    def close(self) -> None:
        with self._lock:
            for det in list(self._detectors.values()):
                if det is not None:
                    try:
                        det.close()
                    except Exception:
                        pass
            self._detectors.clear()


class SenseGuardWebEngine:
    """Thread-safe controller backing the Starlette web app, MJPEG feed, and WebSocket stream."""

    def __init__(self, cfg: AppConfig | None = None, *, enable_camera_loop: bool = True) -> None:
        self.cfg: AppConfig = cfg or load_config()
        self.enable_camera_loop = enable_camera_loop

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.cam_service = LiveCameraService()
        self.balance_cam2_service = LiveCameraService()
        self.mic_monitor = LiveMicMonitor()
        self._detectors = _CleanDetectorManager()
        self.stimulus_ctrl = HDMIStimulusController(display_env=self.cfg.hardware.hdmi_display)

        # Session profile & settings
        self.child_id: str = "CHILD-001"
        self.age_years: int = 4
        self.gender: str = ""
        self.custom_file_name: str = ""
        self.trial_duration_s: float = 15.0
        self.target_calib_deg: float = 15.0
        self.toddler_auto_skip: bool = False
        self.camera_enabled: bool = True
        self.record_videos: bool = True
        self.recordings_dir: Path = default_recordings_dir()
        if self.recordings_dir.is_dir():
            migrate_flat_recordings(self.recordings_dir)
        self._video_recorder: AsyncVideoRecorder | None = None
        self.session_videos: dict[str, str] = {}
        self.gaze_cam_override: int | None = None
        self.balance_cam_override: int | None = None
        self.balance_cam2_override: int | None = None
        self.balance_cam2_disabled: bool = False
        self.audio_device_override: int | None = self.cfg.hardware.audio_device_index
        self.audio_device_name: str | None = None
        self.thermal_printer_override: str | None = (
            None
            if self.cfg.hardware.thermal_printer_device in ("", "auto")
            else self.cfg.hardware.thermal_printer_device
        )
        self.auto_print_thermal: bool = bool(self.cfg.hardware.thermal_auto_print)
        self._thermal_print_lock = threading.Lock()
        self._last_auto_printed_sig: tuple[Any, ...] | None = None
        self._thermal_print_seq: int = 0
        self.thermal_print_status: dict[str, Any] = {
            "seq": 0,
            "status": "idle",
            "mode": "auto",
            "device": None,
            "bytes_sent": 0,
            "message": "",
        }
        self.auto_hdmi_stim: bool = HDMIStimulusController.detect_player() is not None
        self._persist_hw_prefs: bool = bool(
            enable_camera_loop or os.environ.get("SENSEGUARD_HARDWARE_PREFS", "").strip()
        )
        if self._persist_hw_prefs:
            self._load_hardware_prefs()

        # Screening state machine
        self.active_step: StepKey = "gaze"
        self.phase: PhaseKey = "idle"
        self.smart_flow_active: bool = False
        self.pending_next_station: StepKey | None = None
        self.transition_target: StepKey | None = None
        self.transition_until_s: float = 0.0
        self.transition_message: str = ""

        self.gaze_calib: CalibrationProfile = CalibrationProfile(target_yaw_deg=self.target_calib_deg)
        self.auto_calibrator: AutoCalibrator | None = None
        self.trial_buffer: LiveTrialBuffer | None = None
        self.trial_buffer_cam2: LiveTrialBuffer | None = None

        self.tasks_state: dict[str, TaskResult] = {}
        self.latest_report: SessionReport | None = None
        self.last_notice: str = ""
        self.camera_error: str | None = None
        self.camera_running: bool = False
        self.dual_balance_active: bool = False
        self._unavailable_cams: set[int] = set()
        self._last_jpeg_pub_s: float = 0.0
        self._prewarm_started: bool = False
        self._dual_pose_toggle: int = 0
        self._last_pts_cam1: dict[str, tuple[float, float]] | None = None
        self._last_pts_cam2: dict[str, tuple[float, float]] | None = None

        # Live rolling telemetry for speedometer, gaze biometrics & audio bar
        self._gaze_window: deque[int] = deque(maxlen=45)
        self._gaze_xy_buf: deque[tuple[float, float]] = deque(maxlen=3)
        self._last_live_on_screen: bool | None = None
        self._pose_window: deque[PoseFrame] = deque(maxlen=30)
        self._pose_window_cam2: deque[PoseFrame] = deque(maxlen=30)
        self.live_risk_score: float | None = None
        self.live_status_text: str = "Camera ready"
        self.frame_size: list[int] = [1280, 720]
        self.gaze_live: dict[str, Any] = compute_gaze_live_telemetry(None, None, self.gaze_calib, None, None)
        self.pose_live: dict[str, Any] = evaluate_pose_framing("stimming", None)
        self.live_audio_state: dict[str, Any] = {
            "active": False,
            "rms": 0.0,
            "level_pct": 0.0,
            "elapsed_s": 0.0,
            "duration_s": 15.0,
            "cues_done": 0,
            "total_cues": 3,
            "status": "Ready for 3-chime audio capture",
        }

    # --- LIFECYCLE ---

    def start(self) -> None:
        if not self.enable_camera_loop:
            return
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._camera_loop, name="SenseGuardWebCameraLoop", daemon=True
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.5)
            self._worker_thread = None
        with self._lock:
            self._stop_video_recorder_locked()
        self.mic_monitor.stop()
        self.balance_cam2_service.stop()
        self.cam_service.stop()
        self._detectors.close()
        self.stimulus_ctrl.stop()
        with self._frame_cond:
            self._frame_cond.notify_all()

    def _query_input_mics(self, *, refresh_portaudio: bool = False) -> list[dict[str, Any]]:
        if refresh_portaudio and self.phase != "audio_recording" and not self.mic_monitor.is_active:
            try:
                term = getattr(sd, "_terminate", None)
                init = getattr(sd, "_initialize", None)
                if callable(term) and callable(init):
                    term()
                    init()
            except Exception:
                pass
        mics: list[dict[str, Any]] = []
        default_in: int | None = None
        try:
            dev_default = sd.default.device
            if isinstance(dev_default, (list, tuple)) and len(dev_default) >= 1 and dev_default[0] is not None:
                default_in = int(dev_default[0])
            for idx, info in enumerate(sd.query_devices()):
                if int(info.get("max_input_channels", 0)) > 0:
                    mics.append(
                        {
                            "index": idx,
                            "name": str(info.get("name", f"Input {idx}")),
                            "channels": int(info.get("max_input_channels", 1)),
                            "default_sr": int(info.get("default_samplerate", 16000)),
                            "is_default": (idx == default_in),
                        }
                    )
        except Exception:
            pass
        return mics

    def _resolve_audio_device(self, *, mics: list[dict[str, Any]] | None = None) -> tuple[int | None, str]:
        dev_list = mics if mics is not None else self._query_input_mics(refresh_portaudio=False)
        by_idx = {int(m["index"]): str(m["name"]) for m in dev_list}

        # 1. Match saved device name first so ALSA card index shifts across Pi reboots stay locked
        if self.audio_device_name:
            saved_low = self.audio_device_name.lower()
            for m in dev_list:
                if str(m["name"]).lower() == saved_low:
                    return int(m["index"]), str(m["name"])
            base_token = saved_low.split(":")[0].strip()
            if base_token:
                for m in dev_list:
                    if base_token in str(m["name"]).lower():
                        return int(m["index"]), str(m["name"])

        # 2. Explicit numeric index override
        if self.audio_device_override is not None:
            return self.audio_device_override, by_idx.get(self.audio_device_override, f"Input {self.audio_device_override}")

        # 3. Auto-prefer dedicated external USB microphone (e.g. Razer Seiren Mini) over webcam mics
        pref = pick_preferred_usb_mic(dev_list)
        if pref is not None:
            return int(pref["index"]), str(pref["name"])

        # 4. System default input
        for m in dev_list:
            if m.get("is_default"):
                return None, f"System Default ({m['name']})"
        return None, "System Default Microphone"

    def _load_hardware_prefs(self) -> None:
        path = hardware_prefs_path()
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        if "gaze_cam_index" in data:
            v = data["gaze_cam_index"]
            self.gaze_cam_override = None if v in (None, "", "auto") else int(v)
        if "balance_cam_index" in data:
            v = data["balance_cam_index"]
            self.balance_cam_override = None if v in (None, "", "auto") else int(v)
        if "balance_cam2_index" in data:
            v = data["balance_cam2_index"]
            if v in ("off", "none", "disabled"):
                self.balance_cam2_disabled = True
                self.balance_cam2_override = None
            elif v in (None, "", "auto"):
                self.balance_cam2_disabled = False
                self.balance_cam2_override = None
            else:
                self.balance_cam2_disabled = False
                self.balance_cam2_override = int(v)
        if "audio_device_index" in data:
            v = data["audio_device_index"]
            self.audio_device_override = None if v in (None, "", "auto") else int(v)
        if "audio_device_name" in data:
            nm = data["audio_device_name"]
            self.audio_device_name = str(nm).strip() if nm else None
        if "thermal_printer_device" in data:
            tp = data["thermal_printer_device"]
            self.thermal_printer_override = None if tp in (None, "", "auto") else str(tp).strip()
        if "auto_print_thermal" in data:
            self.auto_print_thermal = bool(data["auto_print_thermal"])

    def _save_hardware_prefs(self) -> None:
        if not self._persist_hw_prefs:
            return
        path = hardware_prefs_path()
        payload = {
            "gaze_cam_index": self.gaze_cam_override,
            "balance_cam_index": self.balance_cam_override,
            "balance_cam2_index": "off" if self.balance_cam2_disabled else self.balance_cam2_override,
            "audio_device_index": self.audio_device_override,
            "audio_device_name": self.audio_device_name,
            "thermal_printer_device": self.thermal_printer_override,
            "auto_print_thermal": self.auto_print_thermal,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _effective_cfg(self) -> AppConfig:
        eff_audio_idx, _ = self._resolve_audio_device()
        hw = dataclasses.replace(
            self.cfg.hardware,
            gaze_camera_index=(
                self.gaze_cam_override
                if self.gaze_cam_override is not None
                else self.cfg.hardware.gaze_camera_index
            ),
            stimming_camera_index=(
                self.gaze_cam_override
                if self.gaze_cam_override is not None
                else self.cfg.hardware.stimming_camera_index
            ),
            balance_camera_index=(
                self.balance_cam_override
                if self.balance_cam_override is not None
                else self.cfg.hardware.balance_camera_index
            ),
            balance_camera_2_index=(
                None
                if self.balance_cam2_disabled
                else (
                    self.balance_cam2_override
                    if self.balance_cam2_override is not None
                    else self.cfg.hardware.balance_camera_2_index
                )
            ),
            audio_device_index=eff_audio_idx,
        )
        return dataclasses.replace(self.cfg, hardware=hw)

    def _selected_camera_index(self) -> int:
        eff = self._effective_cfg()
        if self.active_step == "balance":
            return eff.hardware.balance_camera_index
        if self.active_step == "stimming":
            return eff.hardware.stimming_camera_index
        return eff.hardware.gaze_camera_index

    def _refresh_report_locked(self, source_mode: str = "live") -> None:
        if not self.tasks_state:
            self.latest_report = None
            return
        self.latest_report = fuse_session(
            self.tasks_state,
            self.cfg.fusion,
            child_id=self.child_id,
            age_years=self.age_years,
            gender=self.gender or None,
            source_mode=source_mode,
            session_id=self.custom_file_name.strip() or None,
            disclaimer=self.cfg.disclaimer,
        )

    def _resolve_gaze_stimulus(self) -> Path:
        configured = self.cfg.hardware.gaze_stimulus_video
        if configured is not None and configured.is_file():
            return configured
        fallback = project_root() / "data" / "prompts" / "gaze_stimulus_default.mp4"
        if not fallback.is_file():
            generate_default_stimulus_video(fallback)
        return fallback

    # --- USER ACTIONS ---

    def select_step(self, step: StepKey) -> dict[str, Any]:
        with self._lock:
            self.stimulus_ctrl.stop()
            self._stop_video_recorder_locked()
            self.active_step = step
            self.smart_flow_active = False
            self.pending_next_station = None
            self.transition_target = None
            self.trial_buffer = None
            self.trial_buffer_cam2 = None
            self.auto_calibrator = None
            self._gaze_window.clear()
            self._gaze_xy_buf.clear()
            self._last_live_on_screen = None
            self._pose_window.clear()
            self._pose_window_cam2.clear()
            self._last_pts_cam1 = None
            self._last_pts_cam2 = None
            if self.phase != "audio_recording":
                self.phase = "idle"
            if step == "report":
                self._maybe_trigger_auto_thermal_print_locked()
            start_tab_mic = self.enable_camera_loop and step == "audio" and self.phase == "idle"
            stop_tab_mic = step != "audio" and self.mic_monitor.owner == "tab"

        if stop_tab_mic:
            self.mic_monitor.stop()
        elif start_tab_mic and not self.mic_monitor.is_active:
            try:
                dev_idx, dev_name = self._resolve_audio_device()
                self.mic_monitor.start(
                    dev_idx,
                    device_name=dev_name,
                    target_sr=self.cfg.hardware.audio_sample_rate,
                    owner="tab",
                )
            except Exception:
                pass
        return self.get_state()

    def start_smart_screening(self) -> dict[str, Any]:
        """Smart Auto-Flow: Hands-Free Auto-Calibrate -> 1A Gaze -> 3s cue -> 1B Movement -> pause for Audio."""
        with self._lock:
            self.smart_flow_active = True
            self.active_step = "gaze"
            self.pending_next_station = None
            self.transition_target = None
            self.trial_buffer = None
            self._gaze_window.clear()
            self._pose_window.clear()
            self.last_notice = ""

            if self.gaze_calib.degree_verified:
                self._begin_video_recording_locked("gaze")
            else:
                self.auto_calibrator = AutoCalibrator(
                    target_yaw_deg=self.target_calib_deg,
                    target_pitch_deg=10.0,
                    hold_required_s=1.0,
                    face_scan_hold_s=1.5,
                    settle_delay_s=0.40,
                    lock_flash_s=0.35,
                    mode="two_stage_5pt",
                    auto_skip_timeout_s=12.0 if self.toddler_auto_skip else None,
                )
                self._gaze_xy_buf.clear()
                self._last_live_on_screen = None
                self.live_risk_score = None
                self.phase = "calibrating"
            return self.get_state()

    def start_station(self, station: Literal["gaze", "stimming", "audio", "balance"], *, force_calibrate: bool = False) -> dict[str, Any]:
        with self._lock:
            self.active_step = station
            self.pending_next_station = None
            self.transition_target = None
            self.trial_buffer = None
            self.last_notice = ""
            self._gaze_window.clear()
            self._gaze_xy_buf.clear()
            self._last_live_on_screen = None
            self._pose_window.clear()

            if station == "gaze":
                if force_calibrate or not self.gaze_calib.degree_verified:
                    self.gaze_calib = CalibrationProfile(target_yaw_deg=self.target_calib_deg)
                    self.auto_calibrator = AutoCalibrator(
                        target_yaw_deg=self.target_calib_deg,
                        target_pitch_deg=10.0,
                        hold_required_s=1.0,
                        face_scan_hold_s=1.5,
                        settle_delay_s=0.40,
                        lock_flash_s=0.35,
                        mode="two_stage_5pt",
                        auto_skip_timeout_s=12.0 if self.toddler_auto_skip else None,
                    )
                    self.live_risk_score = None
                    self.phase = "calibrating"
                else:
                    self._begin_video_recording_locked("gaze")
            elif station in ("stimming", "balance"):
                self._begin_video_recording_locked(station)
            elif station == "audio":
                self._start_audio_worker_locked()
            return self.get_state()

    def continue_smart_flow(self) -> dict[str, Any]:
        with self._lock:
            nxt = self.pending_next_station
            if nxt is None:
                return self.get_state()
            if nxt == "report":
                self.active_step = "report"
                self.phase = "idle"
                self.pending_next_station = None
                self.smart_flow_active = False
                self._maybe_trigger_auto_thermal_print_locked()
                return self.get_state()
            self.smart_flow_active = True
            return self.start_station(nxt)

    def capture_calibration_point(self) -> dict[str, Any]:
        """Instant Spacebar / click dot capture for Stage 2 calibration (toddler override)."""
        with self._lock:
            if self.phase == "calibrating" and self.auto_calibrator is not None:
                ok, msg = self.auto_calibrator.capture_now(time.monotonic())
                if not ok:
                    self.last_notice = msg
                elif self.auto_calibrator.completed:
                    self.gaze_calib = self.auto_calibrator.profile or CalibrationProfile(
                        target_yaw_deg=self.target_calib_deg
                    )
                    self.auto_calibrator = None
                    self._gaze_window.clear()
                    self._begin_video_recording_locked("gaze")
            return self.get_state()

    def skip_calibration(self) -> dict[str, Any]:
        with self._lock:
            if self.auto_calibrator is not None:
                self.gaze_calib = self.auto_calibrator.skip()
            else:
                self.gaze_calib = CalibrationProfile(
                    calibrated=False,
                    target_yaw_deg=self.target_calib_deg,
                    degree_verified=False,
                )
            self.auto_calibrator = None
            self.last_notice = "Calibration skipped (child refused; logged in report)."
            self._begin_video_recording_locked("gaze")
            return self.get_state()

    def stop_active(self) -> dict[str, Any]:
        with self._lock:
            self.stimulus_ctrl.stop()
            saved_vid = self._stop_video_recorder_locked()
            try:
                if self.phase == "recording" and self.trial_buffer is not None:
                    st_name = self.trial_buffer.station
                    eff = self._effective_cfg()
                    res = self.trial_buffer.finalize(
                        eff,
                        calib=self.gaze_calib if st_name == "gaze" else None,
                    )
                    if (
                        st_name == "balance"
                        and self.trial_buffer_cam2 is not None
                        and self.trial_buffer_cam2.total_frames > 0
                    ):
                        res2 = self.trial_buffer_cam2.finalize(eff)
                        res = fuse_dual_balance_results(res, res2)
                    if saved_vid is not None:
                        res.metrics["recorded_video"] = saved_vid.name
                        self.session_videos[st_name] = saved_vid.name
                        self.last_notice = f"Saved video: {saved_vid.name} -> {self.recordings_dir}"
                    self.tasks_state[st_name] = res
                    self._refresh_report_locked("live")
            except Exception as exc:
                self.last_notice = f"Stop warning: {exc}"
            finally:
                self.trial_buffer = None
                self.trial_buffer_cam2 = None
                self.auto_calibrator = None
                self.transition_target = None
                self.smart_flow_active = False
                self.pending_next_station = None
                if self.phase != "audio_recording":
                    self.phase = "idle"
            return self.get_state()

    def reset_session(self) -> dict[str, Any]:
        with self._lock:
            self.stimulus_ctrl.stop()
            self._stop_video_recorder_locked()
            self.tasks_state = {}
            self.session_videos = {}
            self.latest_report = None
            self.active_step = "gaze"
            self.phase = "idle"
            self.smart_flow_active = False
            self.pending_next_station = None
            self.transition_target = None
            self.trial_buffer = None
            self.trial_buffer_cam2 = None
            self.auto_calibrator = None
            self.gaze_calib = CalibrationProfile(target_yaw_deg=self.target_calib_deg)
            self._gaze_window.clear()
            self._pose_window.clear()
            self._pose_window_cam2.clear()
            self._last_pts_cam1 = None
            self._last_pts_cam2 = None
            self.live_risk_score = None
            self._last_auto_printed_sig = None
            self.thermal_print_status = {
                "seq": self._thermal_print_seq,
                "status": "idle",
                "mode": "auto",
                "device": None,
                "bytes_sent": 0,
                "message": "",
            }
            self.last_notice = "New screening session ready."
            return self.get_state()

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "child_id" in payload:
                cid = str(payload["child_id"]).strip()
                if cid:
                    self.child_id = cid[:48]
            if "age_years" in payload and payload["age_years"] is not None:
                self.age_years = int(max(1, min(99, int(payload["age_years"]))))
            if "gender" in payload:
                self.gender = normalize_gender(payload["gender"]) or ""
            if "custom_file_name" in payload:
                self.custom_file_name = str(payload["custom_file_name"]).strip()
            if "trial_duration_s" in payload:
                self.trial_duration_s = float(max(5.0, min(60.0, float(payload["trial_duration_s"]))))
            if "target_calib_deg" in payload:
                new_deg = float(max(10.0, min(25.0, float(payload["target_calib_deg"]))))
                if new_deg != self.target_calib_deg:
                    self.target_calib_deg = new_deg
                    self.gaze_calib = CalibrationProfile(target_yaw_deg=new_deg)
            if "toddler_auto_skip" in payload:
                self.toddler_auto_skip = bool(payload["toddler_auto_skip"])
            if "camera_enabled" in payload:
                self.camera_enabled = bool(payload["camera_enabled"])
            if "record_videos" in payload:
                self.record_videos = bool(payload["record_videos"])
            if "auto_hdmi_stim" in payload:
                self.auto_hdmi_stim = bool(payload["auto_hdmi_stim"])
            hw_changed = False
            if "auto_print_thermal" in payload:
                self.auto_print_thermal = bool(payload["auto_print_thermal"])
                hw_changed = True
            if "thermal_printer_device" in payload:
                tp = payload["thermal_printer_device"]
                self.thermal_printer_override = None if tp in ("", "auto", None) else str(tp).strip()
                hw_changed = True
            if "gaze_cam_index" in payload:
                val = payload["gaze_cam_index"]
                self.gaze_cam_override = None if val in ("", "auto", None) else int(val)
                self._unavailable_cams.clear()
                hw_changed = True
            if "balance_cam_index" in payload:
                val = payload["balance_cam_index"]
                self.balance_cam_override = None if val in ("", "auto", None) else int(val)
                self._unavailable_cams.clear()
                hw_changed = True
            if "balance_cam2_index" in payload:
                val = payload["balance_cam2_index"]
                if val in ("off", "none", "disabled"):
                    self.balance_cam2_disabled = True
                    self.balance_cam2_override = None
                elif val in ("", "auto", None):
                    self.balance_cam2_disabled = False
                    self.balance_cam2_override = None
                else:
                    self.balance_cam2_disabled = False
                    self.balance_cam2_override = int(val)
                self._unavailable_cams.clear()
                hw_changed = True
            if "audio_device_index" in payload:
                val = payload["audio_device_index"]
                if val in ("", "auto", None):
                    self.audio_device_override = None
                    self.audio_device_name = None
                else:
                    idx_int = int(val)
                    self.audio_device_override = idx_int
                    mics = self._query_input_mics(refresh_portaudio=False)
                    matched = next((str(m["name"]) for m in mics if int(m["index"]) == idx_int), None)
                    self.audio_device_name = matched
                hw_changed = True
            if hw_changed:
                self._save_hardware_prefs()
            self._refresh_report_locked()
            return self.get_state()

    def _stop_video_recorder_locked(self) -> Path | None:
        rec = self._video_recorder
        self._video_recorder = None
        if rec is None:
            return None
        return rec.stop()

    def _begin_video_recording_locked(self, station: Literal["gaze", "stimming", "balance"]) -> None:
        self._stop_video_recorder_locked()
        self.active_step = station
        self.phase = "recording"
        self.trial_buffer = LiveTrialBuffer(station=station, duration_s=self.trial_duration_s)
        self.trial_buffer_cam2 = (
            LiveTrialBuffer(station="balance", duration_s=self.trial_duration_s)
            if station == "balance"
            else None
        )
        if self.record_videos:
            try:
                rec = AsyncVideoRecorder(
                    self.recordings_dir,
                    child_id=self.child_id,
                    station=station,
                    target_fps=15.0,
                )
                rec.start()
                self._video_recorder = rec
            except Exception as exc:
                self._video_recorder = None
                self.last_notice = f"Video recording warning: {exc}"
        if station == "gaze" and self.auto_hdmi_stim:
            self.stimulus_ctrl.show_media(self._resolve_gaze_stimulus(), is_image=False)

    def _finish_station_locked(self, station: str, res: TaskResult) -> None:
        self.stimulus_ctrl.stop()
        saved_vid = self._stop_video_recorder_locked()
        if saved_vid is not None:
            res.metrics["recorded_video"] = saved_vid.name
            self.session_videos[station] = saved_vid.name
        self.tasks_state[station] = res
        self.trial_buffer = None
        self.trial_buffer_cam2 = None
        self._refresh_report_locked("live")
        if res.completed and res.risk_score is not None:
            self.live_risk_score = float(res.risk_score)

        vid_suffix = f" (Saved {saved_vid.name})" if saved_vid is not None else ""
        if self.smart_flow_active:
            if station == "gaze":
                # Auto-chain seamlessly at the same desk: 3s cue -> 1B Movement
                self.phase = "transition"
                self.transition_target = "stimming"
                self.transition_until_s = time.monotonic() + 3.0
                self.transition_message = f"Eye Gaze complete{vid_suffix}. Starting Movement check in 3 s..."
                return
            if station == "stimming":
                # Pause cleanly before Station 2 (Microphone)
                self.phase = "await_continue"
                self.pending_next_station = "audio"
                self.last_notice = f"Desk visual checks complete{vid_suffix}. Ready for Station 2 (Child Audio)."
                return
            if station == "audio":
                # Pause cleanly so parent can walk child to Balance Beam
                self.phase = "await_continue"
                self.pending_next_station = "balance"
                self.last_notice = "Audio complete. Position the child on the balance beam for Station 3."
                return
            if station == "balance":
                self.phase = "idle"
                self.pending_next_station = None
                self.smart_flow_active = False
                self.active_step = "report"
                self.last_notice = f"All 4 screening stations complete{vid_suffix}."
                self._maybe_trigger_auto_thermal_print_locked()
                return

        if saved_vid is not None:
            self.last_notice = f"Saved video: {saved_vid.name} -> {self.recordings_dir}"
        self.phase = "idle"

    def _start_audio_worker_locked(self) -> None:
        if self.phase == "audio_recording":
            return
        # Always release live mic monitor cleanly BEFORE Station 2 opens ALSA for recording
        was_monitoring = self.mic_monitor.is_active
        if was_monitoring:
            self.mic_monitor.stop()
        dev_idx, dev_name = self._resolve_audio_device()
        eff_cfg = self._effective_cfg()
        dur = float(min(self.trial_duration_s, 20.0))
        raw_cues = [float(x) for x in eff_cfg.tasks["audio"].get("multi_cue_times_s", [1.0, 5.5, 10.0])]
        active_cues = [t for t in raw_cues if 0.0 <= t < max(dur - 1.0, 0.5)]
        if not active_cues:
            active_cues = [min(1.0, max(0.2, dur * 0.15))]
        total_cues = len(active_cues)
        noise_thresh = float(eff_cfg.tasks["audio"].get("min_noise_floor_rms", 0.005)) * 2.5
        save_wav = (
            make_recording_output_path(
                self.recordings_dir,
                child_id=self.child_id,
                station="audio",
                ext=".wav",
            )
            if self.record_videos
            else None
        )

        self.phase = "audio_recording"
        self.live_audio_state = {
            "active": True,
            "rms": 0.0,
            "db": -60.0,
            "level_pct": 0.0,
            "elapsed_s": 0.0,
            "duration_s": dur,
            "cues_done": 0,
            "total_cues": total_cues,
            "device_name": dev_name,
            "status": f"Measuring quiet room baseline... (Chime 1/{total_cues} at {active_cues[0]:.1f}s)",
        }

        def _worker() -> None:
            if was_monitoring:
                time.sleep(0.06)
            cue_responded: dict[int, float] = {}

            def _on_level(elapsed_s: float, rms: float, cue_played: bool) -> None:
                cues_done = sum(1 for tc in active_cues if elapsed_s >= tc)
                db_val = float(20.0 * math.log10(max(float(rms), 1e-6)))
                if not cue_played:
                    st_msg = f"Quiet room baseline... Chime 1/{total_cues} next"
                    live_r = 0.0
                else:
                    idx = max(0, cues_done - 1)
                    since = max(0.0, elapsed_s - active_cues[idx])
                    if rms > noise_thresh and since > 0.15 and idx not in cue_responded:
                        cue_responded[idx] = since
                    if idx in cue_responded:
                        rt = cue_responded[idx]
                        st_msg = f"Chime {cues_done}/{total_cues}: Voice detected ({rt:.2f}s)"
                        live_r = min(85.0, max(6.0, (rt / 3.5) * 75.0))
                    else:
                        st_msg = f"Chime {cues_done}/{total_cues} played - listening..."
                        live_r = min(90.0, (since / 3.5) * 85.0)
                with self._lock:
                    self.live_risk_score = round(live_r, 1)
                    self.live_audio_state = {
                        "active": True,
                        "rms": round(float(rms), 4),
                        "db": round(db_val, 1),
                        "level_pct": _db_to_meter_pct(db_val),
                        "elapsed_s": round(float(elapsed_s), 1),
                        "duration_s": dur,
                        "cues_done": cues_done,
                        "total_cues": total_cues,
                        "device_name": dev_name,
                        "status": st_msg,
                    }

            try:
                res = run_audio_station(
                    eff_cfg,
                    record_duration_s=dur,
                    cue_times_s=active_cues,
                    save_wav_path=save_wav,
                    level_callback=_on_level,
                )
                with self._lock:
                    if save_wav is not None and save_wav.is_file() and save_wav.stat().st_size > 0:
                        res.metrics["recorded_audio"] = save_wav.name
                        self.session_videos["audio"] = save_wav.name
                    self.live_audio_state["active"] = False
                    self.live_audio_state["status"] = "Audio capture complete"
                    self._finish_station_locked("audio", res)
                    if save_wav is not None and save_wav.is_file() and not self.smart_flow_active:
                        self.last_notice = f"Saved audio: {save_wav.name} -> {self.recordings_dir}"
            except Exception as exc:
                with self._lock:
                    self.live_audio_state["active"] = False
                    self.live_audio_state["status"] = f"Audio error: {exc}"
                    self.last_notice = f"Audio capture failed: {exc}"
                    self.phase = "idle"

        threading.Thread(target=_worker, name="SenseGuardAudioWorker", daemon=True).start()

    # --- BACKGROUND CAMERA + AI + MJPEG LOOP ---

    def _publish_jpeg(self, frame_bgr: np.ndarray, *, force: bool = False, dual_view: bool = False) -> None:
        now = time.monotonic()
        min_interval_s, max_w, quality = _jpeg_stream_profile()
        if dual_view:
            _, _, _, pane_w, dual_interval_s, dual_quality = _dual_balance_profile()
            min_interval_s = max(min_interval_s, dual_interval_s)
            max_w = max(max_w, pane_w * 2 + 2)
            quality = dual_quality
        if not force and (now - self._last_jpeg_pub_s) < min_interval_s:
            return
        fh, fw = frame_bgr.shape[:2]
        interp = cv2.INTER_LINEAR if _is_raspberry_pi_arm() else cv2.INTER_AREA
        enc_frame = (
            cv2.resize(frame_bgr, (max_w, max(1, int(round(fh * float(max_w) / fw)))), interpolation=interp)
            if fw > max_w
            else frame_bgr
        )
        ok, buf = cv2.imencode(".jpg", enc_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return
        self._last_jpeg_pub_s = now
        with self._frame_cond:
            self._latest_jpeg = buf.tobytes()
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def get_latest_jpeg(self, after_seq: int = -1, timeout_s: float = 0.5) -> tuple[int, bytes] | None:
        with self._frame_cond:
            if self._frame_seq <= after_seq:
                self._frame_cond.wait(timeout=timeout_s)
            if self._latest_jpeg is None or self._frame_seq <= after_seq:
                return None
            return self._frame_seq, self._latest_jpeg

    def _resolve_camera_index(self, desired_idx: int, fallback_idx: int) -> int:
        """Return desired_idx if available, else cache it unavailable and stay on fallback without stalls."""
        if desired_idx == fallback_idx:
            return desired_idx
        if self.cam_service.is_running and self.cam_service.camera_index == desired_idx:
            return desired_idx
        with self._lock:
            if desired_idx in self._unavailable_cams:
                return fallback_idx
        # Probe alternate camera safely without tearing down the active fallback stream first
        probe = open_camera_capture(desired_idx)
        opened = bool(probe.isOpened())
        probe.release()
        if opened:
            return desired_idx
        with self._lock:
            self._unavailable_cams.add(desired_idx)
        return fallback_idx

    def _resolve_optional_camera_index(self, desired_idx: int | None, *, exclude_idx: int) -> int | None:
        """Probe optional secondary Balance camera without disrupting active primary stream."""
        if desired_idx is None or desired_idx == exclude_idx:
            return None
        if self.balance_cam2_service.is_running and self.balance_cam2_service.camera_index == desired_idx:
            return desired_idx
        with self._lock:
            if desired_idx in self._unavailable_cams:
                return None
        probe = open_camera_capture(desired_idx)
        opened = bool(probe.isOpened())
        probe.release()
        if opened:
            return desired_idx
        with self._lock:
            self._unavailable_cams.add(desired_idx)
        return None

    def _maybe_prewarm_pose(self, eff_cfg: AppConfig) -> None:
        if self._prewarm_started or _is_raspberry_pi_arm():
            return
        self._prewarm_started = True

        def _warm() -> None:
            try:
                self._detectors.ensure("pose", eff_cfg)
            except Exception:
                pass

        threading.Thread(target=_warm, name="SenseGuardPosePrewarm", daemon=True).start()

    def _camera_loop(self) -> None:
        last_cam_seq = -1
        last_cam2_seq = -1
        cached_raw2: np.ndarray | None = None
        while not self._stop_event.is_set():
            with self._lock:
                hard_stop = (not self.camera_enabled) or (self.phase == "replaying")
                step = self.active_step
                phase = self.phase
                eff_cfg = self._effective_cfg()
                desired_cam = self._selected_camera_index()

            if hard_stop:
                if self.balance_cam2_service.is_running:
                    self.balance_cam2_service.stop()
                if self.cam_service.is_running:
                    self.cam_service.stop()
                last_cam_seq = -1
                last_cam2_seq = -1
                cached_raw2 = None
                with self._lock:
                    self.camera_running = False
                    self.dual_balance_active = False
                time.sleep(0.12)
                continue

            # Keep primary camera & models warm on Summary; release 2nd Balance cam whenever leaving Station 3
            if step != "balance":
                if self.balance_cam2_service.is_running:
                    self.balance_cam2_service.stop()
                last_cam2_seq = -1
                cached_raw2 = None
                with self._lock:
                    self.dual_balance_active = False

            if step == "report":
                time.sleep(0.08)
                continue

            cam_idx = self._resolve_camera_index(desired_cam, eff_cfg.hardware.gaze_camera_index)
            cam2_idx = (
                self._resolve_optional_camera_index(eff_cfg.hardware.balance_camera_2_index, exclude_idx=cam_idx)
                if step == "balance"
                else None
            )
            dual_balance = step == "balance" and cam2_idx is not None

            if dual_balance:
                cap_w, cap_h, cap_fps, dual_pane_w, _, _ = _dual_balance_profile()
            else:
                cap_w, cap_h = _preferred_web_resolution(eff_cfg)
                cap_fps = eff_cfg.hardware.target_fps
                dual_pane_w = 640

            # Ensure primary camera running (never re-probes unavailable secondary cameras)
            try:
                self.cam_service.ensure_running(
                    cam_idx,
                    width=cap_w,
                    height=cap_h,
                    target_fps=cap_fps,
                    fourcc=eff_cfg.hardware.fourcc,
                )
            except Exception as exc:
                fallback = eff_cfg.hardware.gaze_camera_index
                if cam_idx != fallback:
                    with self._lock:
                        self._unavailable_cams.add(cam_idx)
                    try:
                        self.cam_service.ensure_running(
                            fallback,
                            width=cap_w,
                            height=cap_h,
                            target_fps=cap_fps,
                            fourcc=eff_cfg.hardware.fourcc,
                        )
                        cam_idx = fallback
                        if cam2_idx == cam_idx:
                            cam2_idx = None
                            dual_balance = False
                    except Exception as exc2:
                        with self._lock:
                            self.camera_running = False
                            self.camera_error = str(exc2)
                        time.sleep(0.6)
                        continue
                else:
                    with self._lock:
                        self.camera_running = False
                        self.camera_error = str(exc)
                    time.sleep(0.6)
                    continue

            # Ensure optional 2nd Balance Beam camera running cleanly in parallel at thermal-safe profile
            if dual_balance and cam2_idx is not None:
                try:
                    self.balance_cam2_service.ensure_running(
                        cam2_idx,
                        width=cap_w,
                        height=cap_h,
                        target_fps=cap_fps,
                        fourcc=eff_cfg.hardware.fourcc,
                    )
                except Exception:
                    with self._lock:
                        self._unavailable_cams.add(cam2_idx)
                    self.balance_cam2_service.stop()
                    dual_balance = False
                    cached_raw2 = None
            elif self.balance_cam2_service.is_running:
                self.balance_cam2_service.stop()
                last_cam2_seq = -1
                cached_raw2 = None

            try:
                got = self.cam_service.get_latest_frame(after_seq=last_cam_seq, timeout_s=0.35)
            except Exception as exc:
                self.cam_service.stop()
                last_cam_seq = -1
                with self._lock:
                    self.camera_running = False
                    self.camera_error = str(exc)
                time.sleep(0.5)
                continue
            if got is None:
                continue
            last_cam_seq, raw_frame_bgr = got

            # Non-blocking fetch of 2nd Balance Beam camera frame (falls back to last frame if momentarily ahead)
            raw_frame2_bgr: np.ndarray | None = None
            if dual_balance and self.balance_cam2_service.is_running:
                try:
                    got2 = self.balance_cam2_service.get_latest_frame(after_seq=last_cam2_seq, timeout_s=0.04)
                    if got2 is not None:
                        last_cam2_seq, raw_frame2_bgr = got2
                        cached_raw2 = raw_frame2_bgr
                    else:
                        raw_frame2_bgr = cached_raw2
                except Exception:
                    self.balance_cam2_service.stop()
                    last_cam2_seq = -1
                    cached_raw2 = None
                    dual_balance = False

            # Natural selfie mirroring aligns screen left/right with physical head turns & gaze direction
            frame_bgr = cv2.flip(raw_frame_bgr, 1)
            fh, fw = frame_bgr.shape[:2]
            now_s = time.monotonic()

            # Handle timed 3s transition between 1A Gaze and 1B Movement
            with self._lock:
                if self.phase == "transition" and self.transition_target is not None:
                    if now_s >= self.transition_until_s:
                        nxt = self.transition_target
                        self.transition_target = None
                        if nxt in ("gaze", "stimming", "balance"):
                            self._begin_video_recording_locked(nxt)
                    step = self.active_step
                    phase = self.phase

            infer_max_w = _inference_max_width(step)
            infer_interp = cv2.INTER_LINEAR if _is_raspberry_pi_arm() else cv2.INTER_AREA
            infer_bgr = (
                cv2.resize(
                    frame_bgr,
                    (infer_max_w, max(1, int(round(fh * float(infer_max_w) / fw)))),
                    interpolation=infer_interp,
                )
                if fw > infer_max_w
                else frame_bgr
            )

            # Run clean landmark inference without OpenCV bitmap text banners
            try:
                display_bgr = frame_bgr
                sample: GazeFrameObservation | PoseFrame | None = None
                sample_cam2: PoseFrame | None = None
                on_screen_flag: bool | None = None
                face_box: dict[str, float] | None = None
                pose_pts: dict[str, tuple[float, float]] | None = None
                pose_pts2: dict[str, tuple[float, float]] | None = None
                gaze_prof_snapshot = self.gaze_calib
                dual_frame_rendered = False
                ran_cam1 = False
                ran_cam2 = False

                if step == "gaze":
                    det = self._detectors.ensure("gaze", eff_cfg)
                    res = det.detect_for_video(frame_to_mp_image(infer_bgr), self._detectors.next_ts("gaze"))
                    with self._lock:
                        prof = self.gaze_calib
                        gaze_prof_snapshot = prof
                        elapsed = self.trial_buffer.elapsed_s() if self.trial_buffer is not None else 0.0
                    obs, _, on_scr = process_gaze_result(
                        res,
                        infer_bgr,
                        elapsed,
                        prof,
                        eff_cfg.tasks["gaze"],
                        render_overlay=False,
                    )
                    sample = obs
                    on_screen_flag = on_scr
                    face_lms = res.face_landmarks[0] if getattr(res, "face_landmarks", None) else None
                    face_box = extract_face_box(face_lms, aspect_ratio=float(fw) / float(max(1, fh)))
                    display_bgr = _draw_clean_landmarks(
                        frame_bgr,
                        mode="gaze",
                        face_landmarks=face_lms,
                        gaze_obs=obs,
                        gaze_profile=prof,
                        on_screen=on_scr,
                        calibrating=(phase == "calibrating"),
                        in_place=True,
                    )
                    self._maybe_prewarm_pose(eff_cfg)
                elif step == "balance" and dual_balance and raw_frame2_bgr is not None:
                    frame2_bgr = cv2.flip(raw_frame2_bgr, 1)
                    fh2, fw2 = frame2_bgr.shape[:2]
                    is_arm = _is_raspberry_pi_arm()
                    self._dual_pose_toggle = (self._dual_pose_toggle + 1) % 2
                    run_cam1 = (not is_arm) or (self._dual_pose_toggle == 0)
                    run_cam2 = (not is_arm) or (self._dual_pose_toggle == 1)

                    if run_cam1:
                        det1 = self._detectors.ensure("pose", eff_cfg)
                        res1 = det1.detect_for_video(frame_to_mp_image(infer_bgr), self._detectors.next_ts("pose"))
                        self._last_pts_cam1 = extract_pose_points_from_result(res1)
                    if run_cam2:
                        infer2_bgr = (
                            cv2.resize(
                                frame2_bgr,
                                (infer_max_w, max(1, int(round(fh2 * float(infer_max_w) / fw2)))),
                                interpolation=infer_interp,
                            )
                            if fw2 > infer_max_w
                            else frame2_bgr
                        )
                        det2 = self._detectors.ensure("pose2", eff_cfg)
                        res2 = det2.detect_for_video(frame_to_mp_image(infer2_bgr), self._detectors.next_ts("pose2"))
                        self._last_pts_cam2 = extract_pose_points_from_result(res2)

                    ran_cam1 = run_cam1
                    ran_cam2 = run_cam2
                    pose_pts = self._last_pts_cam1
                    pose_pts2 = self._last_pts_cam2
                    disp1 = _draw_clean_landmarks(frame_bgr, mode="balance", pose_points=pose_pts, in_place=True)
                    disp2 = _draw_clean_landmarks(frame2_bgr, mode="balance", pose_points=pose_pts2, in_place=True)
                    display_bgr = compose_dual_balance_frame(
                        disp1,
                        disp2,
                        label1=f"BEAM CAM 1 ({cam_idx})",
                        label2=f"BEAM CAM 2 ({cam2_idx})",
                        pane_width=dual_pane_w,
                    )
                    dual_frame_rendered = True
                    with self._lock:
                        elapsed = self.trial_buffer.elapsed_s() if self.trial_buffer is not None else 0.0
                    if run_cam1 and pose_pts is not None:
                        sample = PoseFrame(timestamp_s=elapsed, points=pose_pts, aspect_ratio=float(fw / fh) if fh > 0 else 1.0)
                    if run_cam2 and pose_pts2 is not None:
                        sample_cam2 = PoseFrame(timestamp_s=elapsed, points=pose_pts2, aspect_ratio=float(fw2 / fh2) if fh2 > 0 else 1.0)
                elif step in ("stimming", "balance"):
                    det = self._detectors.ensure("pose", eff_cfg)
                    res = det.detect_for_video(frame_to_mp_image(infer_bgr), self._detectors.next_ts("pose"))
                    pts = extract_pose_points_from_result(res)
                    pose_pts = pts
                    display_bgr = _draw_clean_landmarks(frame_bgr, mode=step, pose_points=pts, in_place=True)
                    if pts is not None:
                        with self._lock:
                            elapsed = self.trial_buffer.elapsed_s() if self.trial_buffer is not None else 0.0
                        sample = PoseFrame(timestamp_s=elapsed, points=pts, aspect_ratio=float(fw / fh) if fh > 0 else 1.0)

                self._publish_jpeg(display_bgr, dual_view=dual_frame_rendered)

                with self._lock:
                    self.camera_running = True
                    self.camera_error = None
                    self.dual_balance_active = dual_frame_rendered
                    dfh, dfw = display_bgr.shape[:2]
                    self.frame_size = [int(dfw), int(dfh)]
                    if step == "gaze":
                        gaze_obs_cur = sample if isinstance(sample, GazeFrameObservation) else None
                        if gaze_obs_cur is not None and gaze_obs_cur.is_blink and self._last_live_on_screen is not None:
                            effective_on = self._last_live_on_screen
                        else:
                            effective_on = on_screen_flag
                            if gaze_obs_cur is not None:
                                self._last_live_on_screen = on_screen_flag
                        self._gaze_window.append(1 if effective_on else 0)
                        rolling_on = 100.0 * sum(self._gaze_window) / float(len(self._gaze_window))
                        tel = compute_gaze_live_telemetry(
                            gaze_obs_cur,
                            effective_on,
                            gaze_prof_snapshot,
                            face_box,
                            rolling_on,
                        )
                        if tel["gaze_x"] is not None and tel["gaze_y"] is not None:
                            if not (gaze_obs_cur is not None and gaze_obs_cur.is_blink):
                                self._gaze_xy_buf.append((float(tel["gaze_x"]), float(tel["gaze_y"])))
                            if self._gaze_xy_buf:
                                tel["gaze_x"] = round(float(np.median([p[0] for p in self._gaze_xy_buf])), 3)
                                tel["gaze_y"] = round(float(np.median([p[1] for p in self._gaze_xy_buf])), 3)
                        else:
                            self._gaze_xy_buf.clear()
                        self.gaze_live = tel
                        if gaze_obs_cur is None:
                            self.live_status_text = "No face detected - position head in outline"
                        elif effective_on:
                            self.live_status_text = (
                                f"On-Screen Gaze | Yaw {self.gaze_live['yaw_deg']:+.1f} deg | "
                                f"Iris X {self.gaze_live['iris_x']:.2f}"
                            )
                        else:
                            self.live_status_text = (
                                f"OFF-SCREEN ({self.gaze_live['direction']}) | "
                                f"Yaw {self.gaze_live['yaw_deg']:+.1f} deg | Iris X {self.gaze_live['iris_x']:.2f}"
                            )
                    elif step in ("stimming", "balance"):
                        if isinstance(sample, PoseFrame):
                            self._pose_window.append(sample)
                        if isinstance(sample_cam2, PoseFrame):
                            self._pose_window_cam2.append(sample_cam2)

                        if dual_frame_rendered:
                            p1_eval = evaluate_pose_framing("balance", pose_pts)
                            p2_eval = evaluate_pose_framing("balance", pose_pts2)

                            def _quick_sway(win: deque[PoseFrame]) -> float | None:
                                vals: list[float] = []
                                for pf in win:
                                    lh = pf.points.get("left_hip")
                                    rh = pf.points.get("right_hip")
                                    ls = pf.points.get("left_shoulder")
                                    rs = pf.points.get("right_shoulder")
                                    if lh and rh and ls and rs:
                                        hx = 0.5 * (lh[0] + rh[0])
                                        hy = 0.5 * (lh[1] + rh[1])
                                        sy = 0.5 * (ls[1] + rs[1])
                                        th = max(0.08, abs(hy - sy))
                                        vals.append(hx / th)
                                if len(vals) < 4:
                                    return None
                                return round(float(np.std(vals)), 3)

                            sw1 = _quick_sway(self._pose_window)
                            sw2 = _quick_sway(self._pose_window_cam2)
                            sway_txt = ""
                            if sw1 is not None or sw2 is not None:
                                s1_t = f"{sw1:.3f}" if sw1 is not None else "--"
                                s2_t = f"{sw2:.3f}" if sw2 is not None else "--"
                                sway_txt = f" · Sway C1:{s1_t} C2:{s2_t}"

                            if p1_eval["ready"] and p2_eval["ready"]:
                                self.pose_live = {
                                    "status": "ready",
                                    "ready": True,
                                    "title": "DUAL BEAM READY (CAM 1 + CAM 2)",
                                    "detail": f"Both angles locked{sway_txt}",
                                    "dual_camera": True,
                                    "sway_cam1": sw1,
                                    "sway_cam2": sw2,
                                }
                            elif p1_eval["ready"] or p2_eval["ready"]:
                                ok_tag = "Cam 1" if p1_eval["ready"] else "Cam 2"
                                miss_tag = "Cam 2" if p1_eval["ready"] else "Cam 1"
                                self.pose_live = {
                                    "status": "ready",
                                    "ready": True,
                                    "title": f"DUAL BEAM ACTIVE ({ok_tag} READY)",
                                    "detail": f"Adjust {miss_tag} angle{sway_txt}",
                                    "dual_camera": True,
                                    "sway_cam1": sw1,
                                    "sway_cam2": sw2,
                                }
                            else:
                                self.pose_live = {
                                    "status": "adjust" if (pose_pts or pose_pts2) else "missing",
                                    "ready": False,
                                    "title": p1_eval["title"] if pose_pts else p2_eval["title"],
                                    "detail": "Position child along balance beam visible to both cameras",
                                    "dual_camera": True,
                                    "sway_cam1": sw1,
                                    "sway_cam2": sw2,
                                }
                        else:
                            self.pose_live = evaluate_pose_framing(step, pose_pts)

                        if dual_frame_rendered:
                            n1 = len(pose_pts) if pose_pts else 0
                            n2 = len(pose_pts2) if pose_pts2 else 0
                            self.live_status_text = f"Dual Balance ({cam_idx}+{cam2_idx}) | Cam1:{n1} Cam2:{n2} pts"
                        elif isinstance(sample, PoseFrame):
                            self.live_status_text = f"{self.pose_live['title']} | {len(sample.points)} landmarks"
                        else:
                            self.live_status_text = "Position body in camera"

                    # Advance 2-Stage AutoCalibrator (Stage 1 face scan -> Stage 2 5-pt X-layout fixation)
                    if self.phase == "calibrating" and self.auto_calibrator is not None and step == "gaze":
                        gaze_obs = sample if isinstance(sample, GazeFrameObservation) else None
                        self.auto_calibrator.update(gaze_obs, now_s, face_box=face_box)
                        if self.auto_calibrator.completed:
                            self.gaze_calib = self.auto_calibrator.profile or CalibrationProfile(
                                target_yaw_deg=self.target_calib_deg
                            )
                            self.auto_calibrator = None
                            self._gaze_window.clear()
                            self._begin_video_recording_locked("gaze")

                    # Accumulate active timed video trial
                    elif self.phase == "recording" and self.trial_buffer is not None:
                        if self._video_recorder is not None:
                            self._video_recorder.write_frame(display_bgr)
                        if not dual_frame_rendered or ran_cam1:
                            self.trial_buffer.append(sample)
                        if dual_frame_rendered and ran_cam2 and self.trial_buffer_cam2 is not None:
                            self.trial_buffer_cam2.append(sample_cam2)
                        if self.trial_buffer.elapsed_s() >= self.trial_buffer.duration_s:
                            st_name = self.trial_buffer.station
                            res_done = self.trial_buffer.finalize(
                                eff_cfg,
                                calib=self.gaze_calib if st_name == "gaze" else None,
                            )
                            if (
                                st_name == "balance"
                                and self.trial_buffer_cam2 is not None
                                and self.trial_buffer_cam2.total_frames > 0
                            ):
                                res_cam2 = self.trial_buffer_cam2.finalize(eff_cfg)
                                res_done = fuse_dual_balance_results(res_done, res_cam2)
                            self._finish_station_locked(st_name, res_done)

                    # Update live speedometer risk signal only outside calibration (never spike to 100% mid-calib)
                    if self.phase in ("idle", "recording") and step in ("gaze", "stimming", "balance"):
                        est = _estimate_live_risk(step, self._gaze_window, self._pose_window)
                        if step == "balance" and dual_frame_rendered:
                            est2 = _estimate_live_risk("balance", self._gaze_window, self._pose_window_cam2)
                            if est is not None and est2 is not None:
                                est = round(0.5 * (est + est2), 1)
                            elif est is None:
                                est = est2
                        if est is not None:
                            self.live_risk_score = est

                # Thermal pacing on fanless Raspberry Pi 4B during dual-camera idle preview
                if dual_frame_rendered and _is_raspberry_pi_arm() and phase == "idle":
                    time.sleep(0.020)
            except Exception as exc:
                with self._lock:
                    self.live_status_text = f"Vision warning: {exc}"
                time.sleep(0.05)

    # --- HARDWARE DISCOVERY, REPLAY, RECORDS & EXAMINER PROOF ---

    def list_hardware_devices(self) -> dict[str, Any]:
        with self._lock:
            self._unavailable_cams.clear()
        mics = self._query_input_mics(refresh_portaudio=True)
        resolved_idx, resolved_name = self._resolve_audio_device(mics=mics)
        cams = discover_video_cameras()
        printers = discover_thermal_printers(self.thermal_printer_override)
        resolved_printer = self._resolve_thermal_printer_target()
        return {
            "microphones": mics,
            "cameras": cams,
            "camera_options": [c["index"] for c in cams],
            "thermal_printers": printers,
            "resolved_thermal_printer": resolved_printer,
            "camera_running": self.camera_running,
            "active_camera_index": self.cam_service.camera_index,
            "active_balance_cam2_index": (
                self.balance_cam2_service.camera_index if self.balance_cam2_service.is_running else None
            ),
            "dual_balance_active": self.dual_balance_active,
            "camera_error": self.camera_error,
            "resolved_audio_device_index": resolved_idx,
            "resolved_audio_device_name": resolved_name,
            "mic_monitor": self.mic_monitor.snapshot(),
            "selected": {
                "gaze_cam_index": self.gaze_cam_override,
                "balance_cam_index": self.balance_cam_override,
                "balance_cam2_index": "off" if self.balance_cam2_disabled else self.balance_cam2_override,
                "audio_device_index": self.audio_device_override,
                "audio_device_name": self.audio_device_name,
                "thermal_printer_device": self.thermal_printer_override,
                "auto_print_thermal": self.auto_print_thermal,
            },
        }

    def start_mic_monitor(self, device_index: Any = None, *, owner: str = "settings") -> dict[str, Any]:
        with self._lock:
            if self.phase == "audio_recording":
                raise RuntimeError("Station 2 Audio recording is already active.")
            if device_index is not None:
                if device_index in ("", "auto"):
                    self.audio_device_override = None
                    self.audio_device_name = None
                else:
                    idx_int = int(device_index)
                    self.audio_device_override = idx_int
                    mics = self._query_input_mics(refresh_portaudio=False)
                    self.audio_device_name = next(
                        (str(m["name"]) for m in mics if int(m["index"]) == idx_int),
                        None,
                    )
                self._save_hardware_prefs()
        mics = self._query_input_mics(refresh_portaudio=False)
        dev_idx, dev_name = self._resolve_audio_device(mics=mics)
        return self.mic_monitor.start(
            dev_idx,
            device_name=dev_name,
            target_sr=self.cfg.hardware.audio_sample_rate,
            owner=owner,
        )

    def stop_mic_monitor(self) -> dict[str, Any]:
        return self.mic_monitor.stop()

    def test_microphone(self, duration_s: float = 1.4) -> dict[str, Any]:
        if self.mic_monitor.is_active:
            self.mic_monitor.stop()
        eff = self._effective_cfg()
        dur = max(0.4, min(3.0, duration_s))
        sr = eff.hardware.audio_sample_rate
        dev = eff.hardware.audio_device_index

        def _do_rec(cap_sr: int, cap_ch: int) -> np.ndarray:
            n_samples = max(1600, int(cap_sr * dur))
            buf = sd.rec(
                n_samples,
                samplerate=cap_sr,
                channels=cap_ch,
                dtype="float32",
                device=dev,
                blocking=True,
            )
            arr = np.asarray(buf, dtype=np.float32)
            return np.mean(arr, axis=1) if arr.ndim > 1 else arr.reshape(-1)

        try:
            mono = _do_rec(sr, 1)
        except sd.PortAudioError:
            info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
            nat_sr = int(round(float(info.get("default_samplerate", 48000) or 48000)))
            max_ch = max(1, int(info.get("max_input_channels", 1) or 1))
            try:
                mono = _do_rec(nat_sr, 1)
            except sd.PortAudioError:
                mono = _do_rec(nat_sr, max_ch)
            sr = nat_sr

        rms = float(np.sqrt(np.mean(mono**2))) if len(mono) > 0 else 0.0
        peak = float(np.max(np.abs(mono))) if len(mono) > 0 else 0.0
        db = 20.0 * math.log10(max(rms, 1e-6))
        return {
            "ok": True,
            "rms": round(rms, 5),
            "peak": round(peak, 4),
            "db": round(db, 1),
            "level_pct": round(min(100.0, rms * 1400.0), 1),
            "signal_detected": rms > 0.002,
            "device_index": dev,
            "sample_rate": sr,
        }

    def list_dataset_samples(self) -> list[dict[str, Any]]:
        base = project_root() / "data" / "datasets"
        groups: tuple[tuple[str, str, str, str], ...] = (
            ("ASD Stimming (AV-ASD)", "stimming", "av_asd_clips/stimming", "*.mp4"),
            ("ASD Arm-Flapping (SSBD+)", "stimming", "ssbd_plus_clips/armflapping", "*.mp4"),
            ("ASD Arm-Flapping (StimASD)", "stimming", "stimasd/armflapping", "*.mp4"),
            ("ASD Head-Banging (StimASD)", "stimming", "stimasd/headbanging", "*.mp4"),
            ("Control Background (AV-ASD -> Movement)", "stimming", "av_asd_clips/background", "*.mp4"),
            ("ASD Gait/Toe-Walk (StimASD -> Balance)", "balance", "stimasd/toewalking", "*.mp4"),
            ("Control Background (AV-ASD -> Balance)", "balance", "av_asd_clips/background", "*.mp4"),
            ("ASD Eye Avoidance (AV-ASD)", "gaze", "av_asd_clips/eye_contact_avoidance", "*.mp4"),
            ("Control Background (AV-ASD -> Gaze)", "gaze", "av_asd_clips/background", "*.mp4"),
            ("ASD Non-Responsive Audio (AV-ASD)", "audio", "av_asd_clips/verbal_non_responsive", "*.wav"),
            ("Control Background Audio (AV-ASD)", "audio", "av_asd_clips/background", "*.wav"),
        )
        items: list[dict[str, Any]] = []
        idx = 0
        for group_label, task, rel, pat in groups:
            folder = base / rel
            if not folder.is_dir():
                continue
            for p in sorted(folder.glob(pat))[:6]:
                items.append(
                    {
                        "id": idx,
                        "label": f"{group_label}: {p.name}",
                        "task": task,
                        "path": str(p),
                    }
                )
                idx += 1
        return items

    def run_dataset_sample(self, sample_id: int) -> dict[str, Any]:
        samples = self.list_dataset_samples()
        match = next((s for s in samples if s["id"] == int(sample_id)), None)
        if match is None:
            raise ValueError(f"Unknown dataset sample id: {sample_id}")
        return self._run_replay_file(match["task"], Path(match["path"]), label=match["label"])

    def run_uploaded_replay(
        self,
        station: str,
        filename: str,
        raw_bytes: bytes,
        *,
        onset_ms: float | None = None,
    ) -> dict[str, Any]:
        suffix = Path(filename).suffix or (".wav" if station == "audio" else ".mp4")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        try:
            return self._run_replay_file(station, tmp_path, label=filename, onset_ms=onset_ms)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _run_replay_file(
        self,
        station: str,
        path: Path,
        *,
        label: str,
        onset_ms: float | None = None,
    ) -> dict[str, Any]:
        if station not in TASK_NAMES:
            raise ValueError(f"Unsupported station: {station}")
        with self._lock:
            self.phase = "replaying"
            self.active_step = station  # type: ignore[assignment]
            eff = self._effective_cfg()
        try:
            if station == "gaze":
                res = run_gaze_station(eff, video_source=path)
            elif station == "stimming":
                res = run_stimming_station(eff, video_source=path)
            elif station == "balance":
                res = run_balance_station(eff, video_source=path)
            else:
                res = run_audio_station(eff, wav_source=path, stimulus_onset_ms=onset_ms if (onset_ms and onset_ms > 0) else None)
            with self._lock:
                self.tasks_state[station] = res
                self._refresh_report_locked("replay")
                if res.completed and res.risk_score is not None:
                    self.live_risk_score = float(res.risk_score)
                self.last_notice = f"Replay completed: {label} ({res.risk_score:.1f}%)" if res.risk_score is not None else f"Replay incomplete: {label}"
                self.phase = "idle"
                return self.get_state()
        except Exception:
            with self._lock:
                self.phase = "idle"
            raise

    def save_current_session(self) -> dict[str, Any]:
        with self._lock:
            if not self.tasks_state:
                raise ValueError("No completed stations to save yet.")
            rep, saved_path = finalize_and_save_session(
                self.tasks_state,
                cfg=self.cfg,
                child_id=self.child_id,
                age_years=self.age_years,
                gender=self.gender or None,
                session_name=self.custom_file_name.strip() or None,
                source_mode=self.latest_report.source_mode if self.latest_report else "live",
            )
            self.latest_report = rep
            self.last_notice = f"Saved {saved_path.stem} (.json, .pdf) and updated {DEFAULT_EXCEL_FILENAME}."
            return {
                "saved_json": saved_path.name,
                "saved_pdf": f"{saved_path.stem}.pdf",
                "excel_file": DEFAULT_EXCEL_FILENAME,
                "state": self.get_state(),
            }

    def list_saved_videos(self) -> list[dict[str, Any]]:
        return list_recorded_videos(self.recordings_dir)

    def list_saved_videos_by_station(self) -> list[dict[str, Any]]:
        return list_recorded_videos_by_station(self.recordings_dir)

    def resolve_video_path(self, filename: str, *, folder: str | None = None) -> Path:
        return resolve_recording_path(self.recordings_dir, filename, folder=folder)

    def export_station_zip_bytes(self, station: str) -> tuple[str, bytes]:
        return build_station_zip_bytes(self.recordings_dir, station)

    def list_saved_sessions(self) -> list[dict[str, Any]]:
        sessions_dir = project_root() / "data" / "sessions"
        if not sessions_dir.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        for p in sorted(sessions_dir.glob("*.json"), reverse=True)[:40]:
            try:
                rep = SessionReport.load_json(p)
                rows.append(
                    {
                        "filename": p.name,
                        "session_id": rep.session_id,
                        "child_id": rep.child_id,
                        "age_years": rep.age_years,
                        "gender": rep.gender,
                        "created_at": rep.created_at[:19].replace("T", " "),
                        "overall_risk_score": rep.overall_risk_score,
                        "overall_risk_band": rep.overall_risk_band,
                        "completed_count": rep.completed_count,
                        "scores": {
                            t: (
                                round(float(rep.tasks[t].risk_score), 1)
                                if (t in rep.tasks and rep.tasks[t].completed and rep.tasks[t].risk_score is not None)
                                else None
                            )
                            for t in TASK_NAMES
                        },
                    }
                )
            except Exception:
                continue
        return rows

    def load_saved_session(self, filename: str) -> dict[str, Any]:
        safe_name = Path(filename).name
        target = project_root() / "data" / "sessions" / safe_name
        if not target.is_file():
            raise FileNotFoundError(f"Saved session not found: {safe_name}")
        loaded = SessionReport.load_json(target)
        with self._lock:
            self.tasks_state = dict(loaded.tasks)
            self.latest_report = loaded
            self.child_id = loaded.child_id
            if loaded.age_years is not None:
                self.age_years = int(loaded.age_years)
            self.gender = loaded.gender or ""
            self.active_step = "report"
            self.phase = "idle"
            self.smart_flow_active = False
            self.pending_next_station = None
            # Viewing archived history should not waste paper auto-printing; manual button still prints
            self._last_auto_printed_sig = self._report_print_signature(loaded)
            self.last_notice = f"Loaded saved session: {loaded.session_id}"
            return self.get_state()

    def export_pdf_bytes(self) -> tuple[str, bytes]:
        with self._lock:
            rep = self.latest_report
            if rep is None:
                raise ValueError("No report available to export.")
            data = render_session_pdf_bytes(
                rep, low_max=self.cfg.fusion.low_max, medium_max=self.cfg.fusion.medium_max
            )
            return f"{rep.session_id}.pdf", data

    def export_excel_bytes(self) -> tuple[str, bytes]:
        with self._lock:
            rep = self.latest_report
            if rep is None:
                raise ValueError("No report available to export.")
            master = project_root() / "data" / "sessions" / DEFAULT_EXCEL_FILENAME
            data = render_session_excel_bytes(
                rep,
                existing_excel_path=master if master.is_file() else None,
                low_max=self.cfg.fusion.low_max,
                medium_max=self.cfg.fusion.medium_max,
            )
            return DEFAULT_EXCEL_FILENAME, data

    def export_json_bytes(self) -> tuple[str, bytes]:
        with self._lock:
            rep = self.latest_report
            if rep is None:
                raise ValueError("No report available to export.")
            return f"{rep.session_id}.json", json.dumps(rep.to_dict(), indent=2).encode("utf-8")

    @staticmethod
    def _report_print_signature(rep: SessionReport) -> tuple[Any, ...]:
        task_sig = tuple(
            (
                t,
                bool(rep.tasks[t].completed),
                round(float(rep.tasks[t].risk_score), 2) if rep.tasks[t].risk_score is not None else None,
            )
            for t in TASK_NAMES
            if t in rep.tasks
        )
        return (
            rep.session_id,
            rep.child_id,
            rep.age_years,
            rep.gender,
            int(rep.completed_count),
            task_sig,
        )

    def _resolve_thermal_printer_target(self, device: str | None = None) -> str | None:
        raw = (device if device is not None else self.thermal_printer_override) or self.cfg.hardware.thermal_printer_device
        pref = str(raw).strip() if raw is not None else "auto"
        return resolve_thermal_printer(pref)

    def _set_thermal_status_locked(
        self,
        *,
        status: str,
        mode: str,
        device: str | None,
        bytes_sent: int = 0,
        message: str = "",
    ) -> dict[str, Any]:
        self._thermal_print_seq += 1
        snap = {
            "seq": self._thermal_print_seq,
            "status": status,
            "mode": mode,
            "device": device,
            "bytes_sent": int(bytes_sent),
            "message": message,
        }
        self.thermal_print_status = snap
        return dict(snap)

    def _maybe_trigger_auto_thermal_print_locked(self) -> None:
        if not self.auto_print_thermal:
            return
        rep = self.latest_report
        if rep is None or rep.completed_count <= 0:
            return
        sig = self._report_print_signature(rep)
        if sig == self._last_auto_printed_sig:
            return
        target = self._resolve_thermal_printer_target()
        if target is None:
            return

        receipt = format_thermal_receipt(
            rep,
            low_max=self.cfg.fusion.low_max,
            medium_max=self.cfg.fusion.medium_max,
            columns=self.cfg.hardware.thermal_printer_columns,
        )
        self._last_auto_printed_sig = sig
        self._set_thermal_status_locked(
            status="printing",
            mode="auto",
            device=target,
            message=f"Auto-printing thermal slip to {target}...",
        )

        def _worker() -> None:
            try:
                with self._thermal_print_lock:
                    sent = send_escpos_bytes(target, receipt.escpos_bytes)
                with self._lock:
                    self._set_thermal_status_locked(
                        status="printed",
                        mode="auto",
                        device=target,
                        bytes_sent=sent,
                        message=f"Thermal slip printed automatically ({target}, {sent} B)",
                    )
            except Exception as exc:
                with self._lock:
                    if self._last_auto_printed_sig == sig:
                        self._last_auto_printed_sig = None
                    self._set_thermal_status_locked(
                        status="error",
                        mode="auto",
                        device=target,
                        message=f"Auto-print failed: {exc}",
                    )

        threading.Thread(target=_worker, daemon=True, name="senseguard-auto-thermal").start()

    def print_thermal_summary(self, device: str | None = None) -> dict[str, Any]:
        with self._lock:
            rep = self.latest_report
            if rep is None or rep.completed_count <= 0:
                raise ValueError("Record at least one station before printing a thermal slip.")
            target = self._resolve_thermal_printer_target(device)
            if target is None:
                raise FileNotFoundError(
                    "No thermal printer detected (/dev/rfcomm0 or /dev/usb/lp0). "
                    "Power on the MPT-II and verify Bluetooth RFCOMM in Settings -> Mic & Cameras."
                )
            receipt = format_thermal_receipt(
                rep,
                low_max=self.cfg.fusion.low_max,
                medium_max=self.cfg.fusion.medium_max,
                columns=self.cfg.hardware.thermal_printer_columns,
            )
            sig = self._report_print_signature(rep)
            self._set_thermal_status_locked(
                status="printing",
                mode="manual",
                device=target,
                message=f"Printing thermal slip to {target}...",
            )

        try:
            with self._thermal_print_lock:
                sent = send_escpos_bytes(target, receipt.escpos_bytes)
        except Exception as exc:
            with self._lock:
                self._set_thermal_status_locked(
                    status="error",
                    mode="manual",
                    device=target,
                    message=str(exc),
                )
            raise

        with self._lock:
            self._last_auto_printed_sig = sig
            st = self._set_thermal_status_locked(
                status="printed",
                mode="manual",
                device=target,
                bytes_sent=sent,
                message=f"Printed thermal slip ({target}, {sent} B)",
            )
        return {
            "ok": True,
            "device": target,
            "bytes_sent": sent,
            "preview_text": receipt.preview_text,
            "status": st,
        }

    def print_thermal_test(self, device: str | None = None) -> dict[str, Any]:
        with self._lock:
            target = self._resolve_thermal_printer_target(device)
            if target is None:
                raise FileNotFoundError(
                    "No thermal printer detected (/dev/rfcomm0 or /dev/usb/lp0). "
                    "Power on the MPT-II and bind Bluetooth RFCOMM first."
                )
            cols = self.cfg.hardware.thermal_printer_columns
        receipt = build_thermal_test_receipt(device_label=target, columns=cols)
        with self._thermal_print_lock:
            sent = send_escpos_bytes(target, receipt.escpos_bytes)
        return {
            "ok": True,
            "device": target,
            "bytes_sent": sent,
            "preview_text": receipt.preview_text,
        }

    def render_gauge_data_uri(self) -> str | None:
        with self._lock:
            rep = self.latest_report
            if rep is None:
                return None
            png = render_risk_gauge_png(
                rep.overall_risk_score,
                rep.overall_risk_band,
                low_max=self.cfg.fusion.low_max,
                medium_max=self.cfg.fusion.medium_max,
                title=f"Overall Weighted Risk ({rep.completed_count}/4 stations)",
                subtitle=f"Child: {rep.child_id} | Age: {rep.age_years or 'N/A'} yr | Session: {rep.session_id}",
            )
            return "data:image/png;base64," + base64.b64encode(png).decode("ascii")

    @staticmethod
    def _downsample_series(
        series: dict[str, list[float]],
        *,
        max_points: int = 200,
        envelope_keys: tuple[str, ...] = (),
    ) -> dict[str, list[float]]:
        if not series:
            return {}
        t_vals = series.get("t_s")
        if not t_vals:
            return {}
        n = len(t_vals)
        if n <= max_points:
            return {k: [round(float(v), 5) for v in vals[:n]] for k, vals in series.items() if vals}

        out: dict[str, list[float]] = {k: [] for k, vals in series.items() if vals}
        step = n / float(max_points)
        for b in range(max_points):
            i0 = int(round(b * step))
            i1 = max(i0 + 1, min(n, int(round((b + 1) * step))))
            if i0 >= n:
                break
            mid = min(n - 1, (i0 + i1 - 1) // 2)
            for k, vals in series.items():
                if not vals or k not in out:
                    continue
                seg = vals[i0 : min(len(vals), i1)]
                if not seg:
                    continue
                if k == "t_s":
                    out[k].append(round(float(vals[min(len(vals) - 1, mid)]), 3))
                elif k in envelope_keys:
                    out[k].append(round(float(max(seg)), 5))
                elif k == "on_screen":
                    out[k].append(1.0 if (sum(float(x) for x in seg) / len(seg)) >= 0.5 else 0.0)
                else:
                    mean_v = sum(float(x) for x in seg) / len(seg)
                    best = max(seg, key=lambda x: abs(float(x) - mean_v))
                    out[k].append(round(float(best), 4))
        return out

    def get_session_analytics(self) -> dict[str, Any]:
        """Return downsampled time-series traces and decision-level fusion math for graphical Summary charts."""
        with self._lock:
            low_max = self.cfg.fusion.low_max
            medium_max = self.cfg.fusion.medium_max
            rep = self.latest_report
            weights_cfg = self.cfg.fusion.weights

            # Compute exact renormalized effective weights over completed stations (matching fuse_session)
            active_w_sum = 0.0
            for t in TASK_NAMES:
                res = self.tasks_state.get(t)
                if res is not None and res.completed and res.risk_score is not None:
                    w = float(weights_cfg.get(t, 0.0))
                    if w > 0.0:
                        active_w_sum += w

            fusion_items: list[dict[str, Any]] = []
            formula_parts: list[str] = []
            stations_payload: dict[str, Any] = {}

            for t in TASK_NAMES:
                res = self.tasks_state.get(t)
                cls = classify_station_result(t, res, low_max=low_max, medium_max=medium_max)
                scored = res is not None and res.completed and res.risk_score is not None
                base_w = float(weights_cfg.get(t, 0.0))
                eff_w = (base_w / active_w_sum) if (scored and active_w_sum > 0.0 and base_w > 0.0) else 0.0
                r_val = round(float(res.risk_score), 2) if (scored and res and res.risk_score is not None) else None
                contrib = round(eff_w * float(r_val), 2) if (scored and r_val is not None) else 0.0
                if scored and r_val is not None and eff_w > 0.0:
                    formula_parts.append(f"{eff_w:.2f}({r_val:.1f})")

                fusion_items.append(
                    {
                        "task_name": t,
                        "label": TASK_LABELS[t],
                        "base_weight": round(base_w, 4),
                        "effective_weight": round(eff_w, 4),
                        "completed": scored,
                        "risk_score": round(float(r_val), 1) if r_val is not None else None,
                        "risk_band": cls.risk_band,
                        "behavior_class": cls.behavior_class,
                        "weighted_contribution": contrib,
                        "confidence": round(float(res.confidence), 3) if res is not None else 0.0,
                    }
                )

                metrics = dict(res.metrics) if res is not None else {}
                raw_series = dict(res.series) if res is not None else {}
                env_keys = ("rms",) if t == "audio" else ()
                ds_series = self._downsample_series(raw_series, max_points=600, envelope_keys=env_keys)

                thresholds: dict[str, Any] = {}
                if t == "gaze":
                    g_cfg = self.cfg.tasks["gaze"]
                    yaw_b = float(metrics.get("calib_target_yaw_deg") or g_cfg.get("max_yaw_deg", 15.0))
                    thresholds = {
                        "yaw_bound_deg": round(yaw_b, 1),
                        "max_yaw_deg": float(g_cfg.get("max_yaw_deg", 22.0)),
                    }
                elif t == "stimming":
                    s_cfg = self.cfg.tasks["stimming"]
                    thresholds = {
                        "periodicity_threshold": float(s_cfg.get("min_periodicity_ratio", 0.45)),
                        "band_hz": [float(s_cfg.get("min_freq_hz", 1.5)), float(s_cfg.get("max_freq_hz", 6.0))],
                    }
                elif t == "audio":
                    a_cfg = self.cfg.tasks["audio"]
                    nf = float(metrics.get("noise_floor_rms", a_cfg.get("min_noise_floor_rms", 0.005)) or 0.005)
                    min_fl = float(a_cfg.get("min_noise_floor_rms", 0.005))
                    mult = float(a_cfg.get("vad_energy_multiplier", 2.5))
                    dur = float(res.duration_s) if res is not None else 15.0
                    cue_cnt = int(metrics.get("cue_count", 0) or 0)
                    raw_cues = [float(x) for x in a_cfg.get("multi_cue_times_s", [1.0, 5.5, 10.0])]
                    cues = [c for c in raw_cues if 0.0 <= c < dur] if cue_cnt > 1 else ([1.0] if cue_cnt == 1 else [])
                    thresholds = {
                        "vad_threshold_rms": round(max(min_fl, nf * mult), 5),
                        "noise_floor_rms": round(nf, 5),
                        "cue_times_s": cues,
                    }
                elif t == "balance":
                    b_cfg = self.cfg.tasks["balance"]
                    thresholds = {
                        "sway_bound_norm": float(b_cfg.get("max_sway_std_norm", 0.22)),
                        "beam_half_width_norm": float(b_cfg.get("beam_half_width_norm", 0.45)),
                    }

                stations_payload[t] = {
                    "task_name": t,
                    "label": TASK_LABELS[t],
                    "weight_pct": TASK_WEIGHTS_PCT[t],
                    "completed": scored,
                    "risk_score": round(float(r_val), 1) if r_val is not None else None,
                    "risk_band": cls.risk_band,
                    "behavior_class": cls.behavior_class,
                    "primary_pct_label": cls.primary_pct_label,
                    "primary_pct_value": cls.primary_pct_value,
                    "duration_s": round(float(res.duration_s), 2) if res is not None else 0.0,
                    "confidence": round(float(res.confidence), 3) if res is not None else 0.0,
                    "citation_short": cls.citation_short,
                    "metrics": metrics,
                    "series": ds_series,
                    "thresholds": thresholds,
                }

            overall = (
                round(float(rep.overall_risk_score), 1)
                if (rep is not None and rep.overall_risk_score is not None)
                else None
            )
            overall_band = rep.overall_risk_band if rep is not None else "Incomplete"
            formula_txt = (
                f"R_fused = {' + '.join(formula_parts)} = {overall:.1f}%"
                if (formula_parts and overall is not None)
                else "Complete at least one station to compute multi-modal decision-level fusion."
            )

            return {
                "child_id": self.child_id,
                "age_years": self.age_years,
                "gender": self.gender,
                "fusion": {
                    "overall_risk_score": overall,
                    "overall_risk_band": overall_band,
                    "completed_count": rep.completed_count if rep is not None else 0,
                    "low_max": low_max,
                    "medium_max": medium_max,
                    "formula_text": formula_txt,
                    "citation_short": STATION_CITATIONS["fusion"]["short"],
                    "items": fusion_items,
                },
                "stations": stations_payload,
            }

    def get_examiner_proof(self) -> dict[str, Any]:
        """Return verified architecture, training benchmarks, figures, and full peer-reviewed citations."""
        root = project_root()
        cal_path = root / "data" / "datasets" / "calibration_report.json"
        metrics_path = root / "data" / "datasets" / "paper_metrics_table.json"
        cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else {}
        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else []

        figs_dir = root / "docs" / "figures"
        figures = []
        for fname, title in (
            ("fig_roc_curves_4stations.png", "Out-of-Fold ROC Curves Across All 4 Stations"),
            ("fig_calibration_auc_ci.png", "Bootstrap 95% CI ROC-AUC Validation Summary"),
        ):
            if (figs_dir / fname).is_file():
                figures.append({"url": f"/api/figures/{fname}", "title": title})

        pipeline_rows = [
            {
                "station": "1A. Eye Gaze (30%)",
                "pretrained": "MediaPipe FaceLandmarker (478 landmarks + 4x4 head pose matrix + iris centers)",
                "trained": "5-Fold CV Calibrated Logistic/Threshold Scorer on Figshare 20113592 (n=57) + NIH 15Hz (n=279)",
                "metric": "AUC 0.8086 [95% CI: 0.684, 0.914] | Sens 0.741 / Spec 0.800",
                "classes": STATION_CITATIONS["gaze"]["classes"],
            },
            {
                "station": "1B. Movement / Stimming (30%)",
                "pretrained": "MediaPipe PoseLandmarker (33 body landmarks) + 1.5-6.0 Hz FFT/oscillation physics",
                "trained": "GroupKFold Logistic Calibrator (stimming_calibrator.json) on AV-ASD + SSBD+ + StimASD (86 clips) + DREAM (61 children)",
                "metric": "AUC 0.7402 [95% CI: 0.616, 0.848] | Spec 0.944",
                "classes": STATION_CITATIONS["stimming"]["classes"],
            },
            {
                "station": "2. Child Audio (25%)",
                "pretrained": "Silero VAD v5 (ONNX) + librosa pYIN pitch tracker + per-chime echo blanking",
                "trained": "Dual-Model Logistic RT Calibrator (audio_rt_calibrator.json) on AVSRT (n=409) + ASDSpeech (136) + Zenodo 200495 TD Prosody (n=62)",
                "metric": "AVSRT 3D AUC 0.6638 [0.610, 0.717] | Zenodo TD Low-Risk Spec 75.8%",
                "classes": STATION_CITATIONS["audio"]["classes"],
            },
            {
                "station": "3. Balance Beam (15%)",
                "pretrained": "MediaPipe PoseLandmarker full-body sway, shoulder tilt, hip stability & step-offs",
                "trained": "5-Fold Calibrated Scorer (balance_calibrator.json) on Dryad RGB + Kinect v2 (n=98)",
                "metric": "RGB MediaPipe AUC 0.6704 [0.553, 0.789] | Spec 0.812",
                "classes": STATION_CITATIONS["balance"]["classes"],
            },
        ]

        return {
            "pipeline_rows": pipeline_rows,
            "citations": STATION_CITATIONS,
            "figures": figures,
            "calibration_summary": cal_data,
            "paper_metrics": metrics_data,
        }

    # --- LIVE SNAPSHOT FOR WEBSOCKET / REST ---

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            low_max = self.cfg.fusion.low_max
            medium_max = self.cfg.fusion.medium_max
            stations_out: dict[str, Any] = {}
            done_count = 0
            for t in TASK_NAMES:
                res = self.tasks_state.get(t)
                cls = classify_station_result(t, res, low_max=low_max, medium_max=medium_max)
                scored = res is not None and res.completed and res.risk_score is not None
                if scored:
                    done_count += 1
                stations_out[t] = {
                    "task_name": t,
                    "label": TASK_LABELS[t],
                    "weight_pct": TASK_WEIGHTS_PCT[t],
                    "completed": scored,
                    "risk_score": round(float(res.risk_score), 1) if scored and res and res.risk_score is not None else None,
                    "risk_band": cls.risk_band,
                    "behavior_class": cls.behavior_class,
                    "primary_pct_label": cls.primary_pct_label,
                    "primary_pct_value": cls.primary_pct_value,
                    "citation_short": cls.citation_short,
                    "citation_full": cls.citation_full,
                    "classes_spec": STATION_CITATIONS[t]["classes"],
                    "metrics": res.metrics if res is not None else {},
                    "error_reason": res.error_reason if res is not None else None,
                }

            rec_elapsed = 0.0
            rec_total = self.trial_duration_s
            if self.phase == "recording" and self.trial_buffer is not None:
                rec_elapsed = round(self.trial_buffer.elapsed_s(), 1)
                rec_total = round(self.trial_buffer.duration_s, 1)
            elif self.phase == "audio_recording":
                rec_elapsed = float(self.live_audio_state.get("elapsed_s", 0.0))
                rec_total = float(self.live_audio_state.get("duration_s", 15.0))

            trans_rem = (
                max(0.0, round(self.transition_until_s - time.monotonic(), 1))
                if self.phase == "transition"
                else 0.0
            )

            rep = self.latest_report
            overall_score = round(float(rep.overall_risk_score), 1) if (rep and rep.overall_risk_score is not None) else None
            overall_band = rep.overall_risk_band if rep else "Ready"

            # Decide what the bottom speedometer displays right now
            if self.phase == "calibrating":
                speedo_score = 0.0
                speedo_mode = "CALIBRATING"
                speedo_band = "Calibrating..."
            elif self.phase in ("recording", "audio_recording") or (
                self.phase == "idle" and self.active_step != "report" and self.live_risk_score is not None and overall_score is None
            ):
                speedo_score = self.live_risk_score if self.live_risk_score is not None else 0.0
                speedo_mode = "LIVE"
                speedo_band = risk_band_for_score(speedo_score, low_max=low_max, medium_max=medium_max)
            elif overall_score is not None:
                speedo_score = overall_score
                speedo_mode = f"OVERALL ({done_count}/4)"
                speedo_band = overall_band
            else:
                speedo_score = 0.0
                speedo_mode = "READY"
                speedo_band = "Ready"

            return {
                "child_id": self.child_id,
                "age_years": self.age_years,
                "gender": self.gender,
                "custom_file_name": self.custom_file_name,
                "active_step": self.active_step,
                "phase": self.phase,
                "smart_flow_active": self.smart_flow_active,
                "pending_next_station": self.pending_next_station,
                "transition_message": self.transition_message,
                "transition_remaining_s": trans_rem,
                "recording_elapsed_s": rec_elapsed,
                "recording_total_s": rec_total,
                "completed_count": done_count,
                "camera_running": self.camera_running,
                "camera_error": self.camera_error,
                "dual_balance_active": self.dual_balance_active,
                "frame_size": list(self.frame_size),
                "lite_ui": _is_raspberry_pi_arm(),
                "recordings_dir": str(self.recordings_dir),
                "session_videos": dict(self.session_videos),
                "recording_video_active": self._video_recorder is not None,
                "live_status_text": self.live_status_text,
                "last_notice": self.last_notice,
                "disclaimer": self.cfg.disclaimer,
                "thresholds": {"low_max": low_max, "medium_max": medium_max},
                "calibration": (
                    self.auto_calibrator.snapshot()
                    if self.auto_calibrator is not None
                    else {
                        "active": False,
                        "calib_mode": "two_stage_5pt",
                        "calib_phase": "done" if self.gaze_calib.degree_verified else "idle",
                        "stage": "done" if self.gaze_calib.degree_verified else "idle",
                        "stage_index": self.gaze_calib.calib_points if self.gaze_calib.degree_verified else 0,
                        "total_steps": 5,
                        "axis": "horizontal",
                        "target_screen_x": None,
                        "target_screen_y": None,
                        "target_label": "",
                        "headline": (
                            "2D Eye Gaze Calibrated"
                            if self.gaze_calib.has_affine_model
                            else ("5-Point 2D Calibration Verified" if self.gaze_calib.vertical_verified else ("Calibration verified" if self.gaze_calib.degree_verified else "Ready to calibrate"))
                        ),
                        "detail": (
                            f"5-pt 2D Affine (X {self.gaze_calib.affine_err_x_pct:.1f}% / Y {self.gaze_calib.affine_err_y_pct:.1f}%)"
                            if (self.gaze_calib.has_affine_x and self.gaze_calib.has_affine_y and self.gaze_calib.affine_err_x_pct is not None and self.gaze_calib.affine_err_y_pct is not None)
                            else (
                                f"5-pt Affine X (Err {self.gaze_calib.affine_err_x_pct:.1f}%) + Pitch Y"
                                if (self.gaze_calib.has_affine_x and self.gaze_calib.affine_err_x_pct is not None)
                                else (
                                    f"5-pt 2D locked (RMS {self.gaze_calib.calibration_rms_deg:.1f} deg)"
                                    if (self.gaze_calib.vertical_verified and self.gaze_calib.calibration_rms_deg is not None)
                                    else (f"Locked +/-{int(round(self.gaze_calib.target_yaw_deg))} deg" if self.gaze_calib.degree_verified else "2-stage scan + 5-pt X-grid")
                                )
                            )
                        ),
                        "target_yaw_deg": self.target_calib_deg,
                        "target_pitch_deg": self.gaze_calib.target_pitch_deg,
                        "target_signed_deg": 0.0,
                        "live_yaw_deg": None,
                        "live_pitch_deg": None,
                        "rel_yaw_deg": 0.0,
                        "rel_pitch_deg": 0.0,
                        "aligned": False,
                        "just_locked": False,
                        "can_manual_capture": False,
                        "hold_progress": 1.0 if self.gaze_calib.degree_verified else 0.0,
                        "completed": self.gaze_calib.degree_verified,
                        "skipped": False,
                        "degree_verified": self.gaze_calib.degree_verified,
                        "vertical_verified": self.gaze_calib.vertical_verified,
                        "affine_fitted": self.gaze_calib.has_affine_model,
                        "affine_y_fitted": self.gaze_calib.has_affine_y,
                        "affine_err_x_pct": self.gaze_calib.affine_err_x_pct,
                        "affine_err_y_pct": self.gaze_calib.affine_err_y_pct,
                        "affine_reproj_err_pct": self.gaze_calib.affine_reproj_err_pct,
                        "calib_points": self.gaze_calib.calib_points,
                        "calibration_rms_deg": self.gaze_calib.calibration_rms_deg,
                        "locked": {
                            "position": self.gaze_calib.degree_verified,
                            "center": self.gaze_calib.degree_verified,
                            "left": self.gaze_calib.degree_verified,
                            "right": self.gaze_calib.degree_verified,
                            "up": self.gaze_calib.vertical_verified,
                            "down": self.gaze_calib.vertical_verified,
                            "top_left": self.gaze_calib.has_affine_model,
                            "top_right": self.gaze_calib.has_affine_model,
                            "bottom_left": self.gaze_calib.has_affine_model,
                            "bottom_right": self.gaze_calib.has_affine_model,
                        },
                        "position_verified": self.gaze_calib.degree_verified,
                        "face_in_frame": bool(self.gaze_live.get("face_in_frame", False)),
                        "lock_event_seq": 0,
                        "timeout_remaining_s": None,
                    }
                ),
                "gaze_live": dict(self.gaze_live),
                "pose_live": dict(self.pose_live),
                "audio": dict(self.live_audio_state),
                "mic_monitor": self.mic_monitor.snapshot(),
                "thermal_print": dict(self.thermal_print_status),
                "speedometer": {
                    "score": speedo_score,
                    "band": speedo_band,
                    "mode": speedo_mode,
                    "overall_score": overall_score,
                    "overall_band": overall_band,
                },
                "stations": stations_out,
                "report": {
                    "session_id": rep.session_id,
                    "created_at": rep.created_at,
                    "overall_risk_score": overall_score,
                    "overall_risk_band": overall_band,
                    "completed_count": rep.completed_count,
                    "summary_flags": list(rep.summary_flags),
                    "fusion_citation_short": STATION_CITATIONS["fusion"]["short"],
                    "fusion_citation_full": STATION_CITATIONS["fusion"]["full"],
                }
                if rep is not None
                else None,
                "settings": {
                    "trial_duration_s": self.trial_duration_s,
                    "target_calib_deg": self.target_calib_deg,
                    "toddler_auto_skip": self.toddler_auto_skip,
                    "camera_enabled": self.camera_enabled,
                    "record_videos": self.record_videos,
                    "auto_hdmi_stim": self.auto_hdmi_stim,
                    "gaze_cam_index": self.gaze_cam_override,
                    "balance_cam_index": self.balance_cam_override,
                    "balance_cam2_index": "off" if self.balance_cam2_disabled else self.balance_cam2_override,
                    "audio_device_index": self.audio_device_override,
                    "thermal_printer_device": self.thermal_printer_override,
                    "auto_print_thermal": self.auto_print_thermal,
                },
            }
