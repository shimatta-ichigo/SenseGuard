"""Lightweight fullscreen HDMI stimulus and 3-point gaze target controller.

Designed for Raspberry Pi 4B running SenseGuard headlessly while driving a
dedicated HDMI monitor for the child via mpv (or VLC fallback). Safe no-op
fallback when no external player is installed on a development host.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

CalibPoint = Literal["center", "left", "right"]

_CALIB_POS_X: dict[CalibPoint, float] = {
    "left": 0.14,
    "center": 0.50,
    "right": 0.86,
}


def generate_calibration_target_png(
    position: CalibPoint,
    output_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Create a high-contrast single-dot calibration image for the child HDMI display."""
    if position not in _CALIB_POS_X:
        raise ValueError(f"Unsupported calibration point: {position!r}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)

    cx = int(round(_CALIB_POS_X[position] * width))
    cy = height // 2
    cv2.circle(canvas, (cx, cy), 68, (240, 240, 240), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 42, (40, 180, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 12, (20, 20, 20), -1, cv2.LINE_AA)

    label = f"LOOK HERE ({position.upper()})"
    cv2.putText(
        canvas,
        label,
        (max(20, cx - 125), min(height - 30, cy + 110)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (210, 210, 210),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out), canvas)
    return out


def generate_default_stimulus_video(
    output_path: str | Path,
    *,
    width: int = 960,
    height: int = 540,
    fps: int = 20,
    duration_s: float = 10.0,
) -> Path:
    """Generate a fallback looping child-friendly face/motion stimulus video if none supplied."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open VideoWriter for {out}")

    n_frames = max(1, int(round(fps * duration_s)))
    try:
        for i in range(n_frames):
            t = i / float(fps)
            frame = np.full((height, width, 3), (36, 30, 26), dtype=np.uint8)
            cx = int(round(width * (0.50 + 0.14 * math.sin(2.0 * math.pi * 0.20 * t))))
            cy = int(round(height * (0.50 + 0.06 * math.cos(2.0 * math.pi * 0.40 * t))))

            # Simple friendly high-contrast smiling face target
            cv2.circle(frame, (cx, cy), 92, (80, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 92, (255, 255, 255), 4, cv2.LINE_AA)
            blink = (i % (fps * 3)) < 3
            eye_r = 4 if blink else 12
            cv2.circle(frame, (cx - 32, cy - 22), eye_r, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 32, cy - 22), eye_r, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, cy + 14), (42, 26), 0, 15, 165, (25, 25, 25), 5, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return out


class HDMIStimulusController:
    """Thread-safe subprocess wrapper driving mpv (or vlc) fullscreen on the Pi HDMI output."""

    def __init__(self, *, display_env: str = ":0") -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_media: Path | None = None
        self._display_env = display_env

    @staticmethod
    def detect_player() -> tuple[str, str] | None:
        """Return (player_kind, executable_path) for mpv or vlc if installed."""
        mpv = shutil.which("mpv")
        if mpv:
            return ("mpv", mpv)
        vlc = shutil.which("vlc") or shutil.which("cvlc")
        if vlc:
            return ("vlc", vlc)
        return None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _build_command(self, kind: str, exe: str, media_path: Path, *, is_image: bool) -> list[str]:
        if kind == "mpv":
            cmd = [
                exe,
                "--fs",
                "--no-osc",
                "--no-osd-bar",
                "--no-input-default-bindings",
                "--really-quiet",
            ]
            if is_image:
                cmd.append("--image-display-duration=inf")
            else:
                cmd.append("--loop-file=inf")
            cmd.append(str(media_path))
            return cmd

        cmd = [exe, "--fullscreen", "--no-video-title-show", "--loop", str(media_path)]
        return cmd

    def _launch_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if sys.platform != "win32" and self._display_env and "DISPLAY" not in env:
            env["DISPLAY"] = self._display_env
        return env

    def show_media(self, media_path: str | Path, *, is_image: bool = False) -> tuple[bool, str]:
        """Launch fullscreen playback on the HDMI display; replaces any active window."""
        path = Path(media_path)
        if not path.is_file():
            return False, f"Stimulus asset missing: {path}"

        detected = self.detect_player()
        if detected is None:
            return False, "No external HDMI player (mpv/vlc) found on PATH; running without HDMI window."

        kind, exe = detected
        cmd = self._build_command(kind, exe, path, is_image=is_image)

        with self._lock:
            self._stop_unlocked()
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=self._launch_env(),
            )
            self._active_media = path
        return True, f"HDMI stimulus active ({kind}): {path.name}"

    def show_calibration_point(self, position: CalibPoint, prompts_dir: str | Path) -> tuple[bool, str]:
        img_path = Path(prompts_dir) / f"calib_{position}.png"
        if not img_path.is_file():
            generate_calibration_target_png(position, img_path)
        return self.show_media(img_path, is_image=True)

    def _stop_unlocked(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
            self._active_media = None

    def stop(self) -> None:
        """Stop any running HDMI stimulus subprocess cleanly."""
        with self._lock:
            self._stop_unlocked()
