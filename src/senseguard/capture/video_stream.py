"""Sequential OpenCV video capture and file replay with monotonic timestamps."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


@dataclass(slots=True)
class VideoFrame:
    """Single captured BGR frame paired with strictly monotonic millisecond timestamp."""

    frame_bgr: np.ndarray
    timestamp_ms: int
    index: int


def open_camera_capture(index: int) -> cv2.VideoCapture:
    """Open a live camera using DirectShow on Windows and V4L2 directly on Linux/Pi."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    elif sys.platform.startswith("linux"):
        return cv2.VideoCapture(index, cv2.CAP_V4L2)
    return cv2.VideoCapture(index)


def configure_camera_capture(
    cap: cv2.VideoCapture,
    *,
    width: int = 640,
    height: int = 480,
    target_fps: int = 30,
    fourcc: str = "MJPG",
) -> None:
    """Minimize camera queue lag with fast HD 16:9 negotiation and safe 640x480 fallback."""
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    req_w, req_h = int(width), int(height)
    cur_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    cur_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if req_w > 640:
        # Negotiate MJPG prior to HD resolution so Windows UVC webcams sustain 30 fps instead of ~7 fps YUY2
        if len(fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        cap.set(cv2.CAP_PROP_FPS, int(target_fps))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if actual_w < 960 or actual_h < 540:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return

    if cur_w != req_w or cur_h != req_h:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)

    # Forcing MJPG/15fps on Windows DirectShow at 640x480 can trigger a ~2s UVC stream reset;
    # keep native DirectShow speed for 640x480 on Windows and apply explicit settings on Linux/Pi.
    if sys.platform != "win32":
        if len(fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FPS, int(target_fps))


def frame_to_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    """Convert an OpenCV BGR uint8 frame to a contiguous MediaPipe SRGB Image."""
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def iter_video_frames(
    source: int | str | Path,
    *,
    width: int = 640,
    height: int = 480,
    target_fps: int = 15,
    fourcc: str = "MJPG",
    max_duration_s: float | None = None,
    frame_stride: int = 1,
) -> Iterator[VideoFrame]:
    """Yield VideoFrame objects sequentially from a webcam index or video file.

    Enforces strictly monotonic timestamp_ms so MediaPipe RunningMode.VIDEO never
    rejects duplicate timestamps, and always releases VideoCapture on exit.
    """
    is_live_camera = isinstance(source, int)
    cap_source: int | str = source if is_live_camera else str(source)
    if not is_live_camera and not Path(cap_source).is_file():
        raise FileNotFoundError(f"Video file not found: {cap_source}")

    cap = open_camera_capture(source) if is_live_camera else cv2.VideoCapture(str(cap_source))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video source: {source!r}")

    read_any_frame = False
    try:
        if is_live_camera:
            configure_camera_capture(
                cap,
                width=width,
                height=height,
                target_fps=target_fps,
                fourcc=fourcc,
            )

        native_fps = cap.get(cv2.CAP_PROP_FPS)
        effective_fps = float(native_fps) if native_fps and native_fps > 1.0 else float(target_fps)

        start_wall = time.monotonic()
        last_ts = -1
        raw_index = 0
        yielded_index = 0
        stride = max(1, int(frame_stride))

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            read_any_frame = True

            if is_live_camera:
                elapsed_s = time.monotonic() - start_wall
                raw_ts = int(elapsed_s * 1000.0)
            else:
                elapsed_s = raw_index / effective_fps
                raw_ts = int(elapsed_s * 1000.0)

            if max_duration_s is not None and elapsed_s > max_duration_s:
                break

            if raw_index % stride == 0:
                ts_ms = max(last_ts + 1, raw_ts)
                last_ts = ts_ms
                yield VideoFrame(frame_bgr=frame, timestamp_ms=ts_ms, index=yielded_index)
                yielded_index += 1

            raw_index += 1
    finally:
        cap.release()

    if is_live_camera and not read_any_frame:
        raise RuntimeError(f"Camera {source} opened but produced 0 frames.")
