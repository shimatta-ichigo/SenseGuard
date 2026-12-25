"""Hardware & inference benchmark for Raspberry Pi 4B vs. PC comparison tables."""

from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from senseguard.capture.video_stream import (
    configure_camera_capture,
    frame_to_mp_image,
    open_camera_capture,
)
from senseguard.config import load_config, project_root
from senseguard.modules.audio import analyze_audio_signal
from senseguard.modules.vad import compute_silero_frame_probs


def read_pi_vcgencmd(arg: str) -> str:
    """Query Raspberry Pi firmware telemetry via vcgencmd if available."""
    try:
        out = subprocess.check_output(["vcgencmd", arg], text=True, timeout=2)
        return out.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return "N/A"


def _collect_frames(
    width: int,
    height: int,
    n_frames: int,
    live_camera: int | None,
) -> tuple[list[np.ndarray], str]:
    if live_camera is None:
        rng = np.random.default_rng(7)
        base = rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)
        return [base for _ in range(n_frames + 1)], "synthetic"

    cap = open_camera_capture(live_camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open live camera index {live_camera} for benchmark.")
    configure_camera_capture(cap, width=width, height=height)
    frames: list[np.ndarray] = []
    try:
        while len(frames) < n_frames + 1:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            frames.append(frm)
    finally:
        cap.release()
    if len(frames) < 2:
        raise RuntimeError(f"Camera {live_camera} returned fewer than 2 frames.")
    return frames, f"camera_{live_camera}"


def bench_mediapipe_model(
    kind: str,
    model_path: str,
    frames: list[np.ndarray],
) -> tuple[float, float]:
    """Measure average inference FPS and latency (ms/frame)."""
    base_opts = mp_python.BaseOptions(model_asset_path=model_path)
    if kind == "face":
        detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_facial_transformation_matrixes=True,
            )
        )
    else:
        detector = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
        )

    n_eval = max(1, len(frames) - 1)
    try:
        detector.detect_for_video(frame_to_mp_image(frames[0]), 0)
        t0 = time.perf_counter()
        for idx in range(1, len(frames)):
            detector.detect_for_video(frame_to_mp_image(frames[idx]), idx * 33)
        elapsed = time.perf_counter() - t0
    finally:
        detector.close()

    fps = n_eval / max(elapsed, 1e-6)
    ms_per_frame = (elapsed * 1000.0) / n_eval
    return fps, ms_per_frame


def bench_audio_pipeline(cfg_audio: dict[str, Any], silero_path: Path) -> tuple[float | None, float]:
    """Measure Silero VAD ONNX latency and full Station 2 pipeline latency on a 5 s 16 kHz buffer."""
    sr = 16000
    t = np.linspace(0.0, 5.0, sr * 5, endpoint=False)
    rng = np.random.default_rng(42)
    sig = rng.normal(0.0, 0.002, size=len(t)).astype(np.float32)
    vm = (t >= 1.8) & (t <= 3.3)
    sig[vm] += (0.22 * np.sin(2.0 * np.pi * (250.0 + 40.0 * np.sin(2.0 * np.pi * t[vm])) * t[vm])).astype(
        np.float32
    )

    frame_times_ms = np.arange(0.0, 5000.0, 10.0, dtype=np.float64)
    silero_ms: float | None = None
    if silero_path.is_file():
        t0 = time.perf_counter()
        probs = compute_silero_frame_probs(sig, sr, frame_times_ms, silero_path)
        if probs is not None:
            silero_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    analyze_audio_signal(
        sig,
        sr,
        cfg_audio,
        stimulus_onset_ms=1000.0,
        cue_duration_ms=450.0,
        silero_model_path=silero_path,
    )
    total_audio_ms = (time.perf_counter() - t1) * 1000.0
    return silero_ms, total_audio_ms


def append_benchmark_csv(csv_path: Path, row: dict[str, Any]) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SenseGuard hardware, FPS, memory, and audio latency.")
    parser.add_argument("--frames", type=int, default=60, help="Frames per vision model benchmark.")
    parser.add_argument(
        "--live-camera",
        type=int,
        default=None,
        help="Optional webcam index to benchmark on real frames instead of synthetic frames.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=project_root() / "data" / "benchmarks" / "hardware_bench.csv",
        help="CSV log path for PC vs. Raspberry Pi comparison tables.",
    )
    args = parser.parse_args()

    cfg = load_config()
    proc = psutil.Process()
    psutil.cpu_percent(interval=None)

    host_str = f"{platform.system()} {platform.machine()}"
    temp_before = read_pi_vcgencmd("measure_temp")
    throttled_before = read_pi_vcgencmd("get_throttled")

    print(f"Host: {host_str} | Python {platform.python_version()} | CPUs: {psutil.cpu_count(logical=True)}")
    print(f"SoC Temp (start): {temp_before} | Throttled: {throttled_before}")

    print("\n--- Audio Input Devices ---")
    try:
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                print(f"  [{idx}] {dev['name']} (ch={dev['max_input_channels']}, sr={dev['default_samplerate']})")
    except Exception as exc:
        print(f"  Audio query failed: {exc}")

    print("\n--- Camera Probe (indices 0..3) ---")
    avail_cams: list[int] = []
    for cam_idx in range(4):
        cap = open_camera_capture(cam_idx)
        ok = cap.isOpened()
        cap.release()
        if ok:
            avail_cams.append(cam_idx)
            print(f"  Camera index {cam_idx}: AVAILABLE")

    w, h = cfg.hardware.frame_width, cfg.hardware.frame_height
    frames, frame_src = _collect_frames(w, h, args.frames, args.live_camera)
    print(f"\n--- MediaPipe Inference Benchmark ({w}x{h}, {len(frames) - 1} frames, src={frame_src}) ---")

    fps_face, ms_face = (0.0, 0.0)
    if cfg.models.face_landmarker_path.is_file():
        fps_face, ms_face = bench_mediapipe_model("face", str(cfg.models.face_landmarker_path), frames)
        print(f"  FaceLandmarker:     {fps_face:.2f} FPS ({ms_face:.1f} ms/frame)")
    else:
        print(f"  FaceLandmarker:     MISSING ({cfg.models.face_landmarker_path})")

    fps_pose, ms_pose = (0.0, 0.0)
    if cfg.models.pose_landmarker_path.is_file():
        fps_pose, ms_pose = bench_mediapipe_model("pose", str(cfg.models.pose_landmarker_path), frames)
        print(f"  PoseLandmarkerLite: {fps_pose:.2f} FPS ({ms_pose:.1f} ms/frame)")
    else:
        print(f"  PoseLandmarkerLite: MISSING ({cfg.models.pose_landmarker_path})")

    print("\n--- Station 2 Audio Benchmark (5.0 s @ 16 kHz) ---")
    silero_ms, total_audio_ms = bench_audio_pipeline(cfg.tasks["audio"], cfg.models.silero_vad_path)
    print(f"  Silero VAD ONNX:    {f'{silero_ms:.1f} ms' if silero_ms is not None else 'N/A (fallback)'}")
    print(f"  Full Audio Station: {total_audio_ms:.1f} ms (VAD + librosa.pyin + MFCC)")

    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    cpu_pct = psutil.cpu_percent(interval=0.2)
    temp_after = read_pi_vcgencmd("measure_temp")
    throttled_after = read_pi_vcgencmd("get_throttled")
    print(f"\nRSS Memory: {rss_mb:.1f} MB | CPU: {cpu_pct:.1f}% | Post Temp: {temp_after} | Throttled: {throttled_after}")

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": host_str,
        "python_version": platform.python_version(),
        "frame_source": frame_src,
        "resolution": f"{w}x{h}",
        "n_frames": len(frames) - 1,
        "face_fps": round(fps_face, 2),
        "face_ms": round(ms_face, 2),
        "pose_fps": round(fps_pose, 2),
        "pose_ms": round(ms_pose, 2),
        "silero_vad_5s_ms": round(silero_ms, 2) if silero_ms is not None else "",
        "audio_full_5s_ms": round(total_audio_ms, 2),
        "rss_mb": round(rss_mb, 1),
        "cpu_pct": round(cpu_pct, 1),
        "temp_before": temp_before,
        "temp_after": temp_after,
        "throttled_after": throttled_after,
        "cameras_found": ";".join(str(c) for c in avail_cams),
    }
    saved = append_benchmark_csv(args.csv_out, row)
    print(f"Logged benchmark row -> {saved}")


if __name__ == "__main__":
    main()
