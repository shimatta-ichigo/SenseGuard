"""Thread-safe always-on camera stream and single-active-model runner."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from senseguard.capture.preview import draw_header_banner, draw_pose_overlay
from senseguard.capture.video_stream import (
    configure_camera_capture,
    frame_to_mp_image,
    open_camera_capture,
)
from senseguard.config import AppConfig
from senseguard.modules.balance import score_balance_sequence
from senseguard.modules.gaze import (
    GazeFrameObservation,
    process_gaze_result,
    score_gaze_observations,
)
from senseguard.modules.pose_utils import PoseFrame, extract_pose_points_from_result
from senseguard.modules.stimming import score_pose_sequence
from senseguard.schemas import CalibrationProfile, TaskResult

LiveMode = Literal["preview", "gaze", "stimming", "audio", "balance"]


class LiveCameraService:
    """Keeps one webcam open in a background reader thread for zero-stall switching."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._camera_index: int | None = None
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    @property
    def camera_index(self) -> int | None:
        return self._camera_index

    def ensure_running(
        self,
        camera_index: int,
        *,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        fourcc: str = "MJPG",
    ) -> None:
        """Start reader thread on camera_index or reuse it if already streaming."""
        if self.is_running and self._camera_index == camera_index:
            return

        self.stop()
        self._stop_event.clear()
        self._camera_index = camera_index
        self._latest_frame = None
        self._frame_seq = 0
        self._error = None

        opened_event = threading.Event()
        open_err: list[str] = []

        def _worker() -> None:
            # Open, configure, read, and release strictly on one thread (Windows DirectShow COM affinity)
            cap = open_camera_capture(camera_index)
            if not cap.isOpened():
                cap.release()
                open_err.append(f"Unable to open camera index {camera_index}.")
                opened_event.set()
                return
            try:
                configure_camera_capture(
                    cap,
                    width=width,
                    height=height,
                    target_fps=target_fps,
                    fourcc=fourcc,
                )
            except Exception:
                pass
            self._cap = cap
            opened_event.set()

            consec_failures = 0
            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        consec_failures += 1
                        if consec_failures <= 15 and not self._stop_event.is_set():
                            time.sleep(0.025)
                            continue
                        with self._cond:
                            self._error = f"Camera {self._camera_index} stopped returning frames."
                            self._cond.notify_all()
                        break
                    consec_failures = 0
                    with self._cond:
                        self._latest_frame = frame
                        self._frame_seq += 1
                        self._error = None
                        self._cond.notify_all()
            finally:
                cap.release()

        self._thread = threading.Thread(target=_worker, name="SenseGuardCamReader", daemon=True)
        self._thread.start()
        opened_event.wait(timeout=8.0)
        if open_err:
            self.stop()
            raise RuntimeError(open_err[0])
        if not opened_event.is_set():
            self.stop()
            raise RuntimeError(f"Timed out opening camera index {camera_index}.")

    def get_latest_frame(
        self,
        *,
        after_seq: int = -1,
        timeout_s: float = 1.0,
    ) -> tuple[int, np.ndarray] | None:
        """Wait briefly for a newer frame than after_seq and return a copy."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while (
                (self._latest_frame is None or self._frame_seq <= after_seq)
                and self._error is None
                and not self._stop_event.is_set()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

            if self._error is not None:
                raise RuntimeError(self._error)
            if self._latest_frame is None:
                return None
            return self._frame_seq, self._latest_frame.copy()

    def stop(self) -> None:
        """Signal the reader thread to exit and wait for camera release."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._cap = None
        self._camera_index = None
        self._latest_frame = None
        self._error = None


class ActiveModelRunner:
    """Manages strictly one MediaPipe detector at a time for seamless station switching."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kind: Literal["none", "gaze", "pose"] = "none"
        self._detector: Any = None
        self._last_ts_ms: int = 0

    @property
    def active_kind(self) -> str:
        return self._kind

    def _next_ts_ms(self) -> int:
        now_ms = int(time.monotonic() * 1000.0)
        self._last_ts_ms = max(self._last_ts_ms + 1, now_ms)
        return self._last_ts_ms

    def _ensure_detector(self, needed_kind: Literal["gaze", "pose"], cfg: AppConfig) -> Any:
        if self._kind == needed_kind and self._detector is not None:
            return self._detector

        self._close_unlocked()
        if needed_kind == "gaze":
            model_path = cfg.models.face_landmarker_path
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"FaceLandmarker bundle missing: {model_path}. Run scripts/download_models.py."
                )
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_facial_transformation_matrixes=True,
            )
            self._detector = vision.FaceLandmarker.create_from_options(opts)
        else:
            model_path = cfg.models.pose_landmarker_path
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"PoseLandmarker bundle missing: {model_path}. Run scripts/download_models.py."
                )
            opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
            self._detector = vision.PoseLandmarker.create_from_options(opts)

        self._kind = needed_kind
        self._last_ts_ms = int(time.monotonic() * 1000.0)
        return self._detector

    def _close_unlocked(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            finally:
                self._detector = None
                self._kind = "none"

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def process_frame(
        self,
        mode: LiveMode,
        frame_bgr: np.ndarray,
        cfg: AppConfig,
        *,
        elapsed_s: float = 0.0,
        total_s: float | None = None,
        calib: CalibrationProfile | None = None,
        calib_prompt: str | None = None,
        calib_target_deg: float | None = None,
    ) -> tuple[np.ndarray, GazeFrameObservation | PoseFrame | None, str]:
        """Run the active station's overlay/extraction on one BGR frame."""
        if mode in ("preview", "audio"):
            banner = (
                "CHILD AUDIO STATION READY (CAMERA ON)"
                if mode == "audio"
                else "LIVE CAMERA PREVIEW (ALWAYS ON)"
            )
            annotated = draw_header_banner(
                frame_bgr.copy(),
                banner,
                (235, 200, 70),
                elapsed_s,
                total_s,
            )
            return annotated, None, banner

        with self._lock:
            if mode == "gaze":
                detector = self._ensure_detector("gaze", cfg)
                ts_ms = self._next_ts_ms()
                result = detector.detect_for_video(frame_to_mp_image(frame_bgr), ts_ms)
                profile = calib or CalibrationProfile()
                obs, annotated, on_screen = process_gaze_result(
                    result,
                    frame_bgr,
                    elapsed_s,
                    profile,
                    cfg.tasks["gaze"],
                    render_overlay=True,
                    total_s=total_s,
                    calib_prompt=calib_prompt,
                    calib_target_deg=calib_target_deg,
                )
                assert annotated is not None
                if obs is None:
                    status = "No face detected — position child facing camera."
                elif on_screen:
                    status = f"ON-SCREEN gaze | yaw={obs.yaw_deg:.1f} deg | iris_x={obs.iris_x:.2f}"
                else:
                    status = f"LOOKING AWAY | yaw={obs.yaw_deg:.1f} deg | iris_x={obs.iris_x:.2f}"
                return annotated, obs, status

            detector = self._ensure_detector("pose", cfg)
            ts_ms = self._next_ts_ms()
            result = detector.detect_for_video(frame_to_mp_image(frame_bgr), ts_ms)
            points = extract_pose_points_from_result(result)
            label = "STIMMING" if mode == "stimming" else "BALANCE"
            annotated = draw_pose_overlay(
                frame_bgr,
                points,
                station_label=label,
                elapsed_s=elapsed_s,
                total_s=total_s,
            )
            if points is None:
                return annotated, None, f"{label}: No body landmarks detected."
            fh, fw = frame_bgr.shape[:2]
            ar = float(fw / fh) if fh > 0 else 1.0
            pf = PoseFrame(timestamp_s=elapsed_s, points=points, aspect_ratio=ar)
            return annotated, pf, f"{label}: Tracking {len(points)} body landmarks."


@dataclass(slots=True)
class LiveTrialBuffer:
    """Accumulates frames during a timed live video trial for clean scoring."""

    station: Literal["gaze", "stimming", "balance"]
    duration_s: float
    started_at: float = field(default_factory=time.monotonic)
    total_frames: int = 0
    gaze_obs: list[GazeFrameObservation] = field(default_factory=list)
    pose_frames: list[PoseFrame] = field(default_factory=list)

    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def append(self, sample: GazeFrameObservation | PoseFrame | None) -> None:
        self.total_frames += 1
        if sample is None:
            return
        if isinstance(sample, GazeFrameObservation):
            self.gaze_obs.append(sample)
        elif isinstance(sample, PoseFrame):
            self.pose_frames.append(sample)

    def finalize(self, cfg: AppConfig, calib: CalibrationProfile | None = None) -> TaskResult:
        elapsed = self.elapsed_s()
        if self.station == "gaze":
            return score_gaze_observations(
                self.gaze_obs,
                self.total_frames,
                elapsed,
                calib,
                cfg.tasks["gaze"],
            )
        if self.station == "stimming":
            return score_pose_sequence(
                self.pose_frames,
                self.total_frames,
                elapsed,
                cfg.tasks["stimming"],
            )
        return score_balance_sequence(
            self.pose_frames,
            self.total_frames,
            elapsed,
            cfg.tasks["balance"],
        )
