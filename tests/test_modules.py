"""Unit and end-to-end tests for gaze, stimming, audio, balance, and runners."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

from senseguard.capture.audio_io import generate_chime_wav
from senseguard.capture.preview import draw_gaze_overlay, draw_pose_overlay
from senseguard.config import load_config
from senseguard.modules.audio import analyze_audio_file, analyze_audio_signal
from senseguard.modules.balance import analyze_balance_video, score_balance_sequence
from senseguard.modules.gaze import (
    GazeFrameObservation,
    analyze_gaze_video,
    calibrate_from_observations,
    score_gaze_observations,
)
from senseguard.modules.pose_utils import (
    PoseFrame,
    pose_frames_from_dream_session,
    pose_frames_from_openpose_body25,
)
from senseguard.modules.stimming import analyze_stimming_video, score_pose_sequence
from senseguard.session_runner import finalize_and_save_session


def test_gaze_calibration_and_aversion_scoring() -> None:
    cfg = load_config().tasks["gaze"]
    center = [GazeFrameObservation(0.1 * i, 0.50, 0.50, 2.0, -1.0) for i in range(10)]
    left = [GazeFrameObservation(0.1 * i, 0.36, 0.50, -5.0, -1.0) for i in range(5)]
    right = [GazeFrameObservation(0.1 * i, 0.64, 0.50, 8.0, -1.0) for i in range(5)]
    calib = calibrate_from_observations(center, left, right)
    assert calib.calibrated is True

    # 60% looking at screen, 40% turning head strongly away (> max_yaw_deg)
    obs: list[GazeFrameObservation] = []
    for i in range(30):
        yaw = 2.0 if i < 18 else 40.0
        obs.append(GazeFrameObservation(i * 0.1, 0.50, 0.50, yaw, -1.0))

    res = score_gaze_observations(obs, total_frames=30, duration_s=3.0, calib=calib, cfg=cfg)
    assert res.completed is True
    assert res.metrics["social_gaze_ratio"] == pytest.approx(0.6)
    assert res.risk_score == pytest.approx(40.0)
    assert res.metrics["aversion_count"] == 1


def test_gaze_insufficient_detection_marks_incomplete() -> None:
    cfg = load_config().tasks["gaze"]
    obs = [GazeFrameObservation(0.1, 0.50, 0.50, 0.0, 0.0)]
    res = score_gaze_observations(obs, total_frames=50, duration_s=5.0, calib=None, cfg=cfg)
    assert res.completed is False
    assert res.risk_score is None


def test_stimming_detects_3hz_oscillation_and_ignores_slow_motion() -> None:
    cfg = load_config().tasks["stimming"]
    fps = 15.0
    duration_s = 10.0
    n_frames = int(fps * duration_s)

    flapping_frames: list[PoseFrame] = []
    calm_frames: list[PoseFrame] = []
    for idx in range(n_frames):
        t = idx / fps
        flap_dx = 0.12 * math.sin(2.0 * math.pi * 3.0 * t) if 2.0 <= t <= 7.0 else 0.0
        calm_dx = 0.03 * math.sin(2.0 * math.pi * 0.25 * t)

        base_pts = {
            "nose": (0.50, 0.30),
            "left_shoulder": (0.60, 0.45),
            "right_shoulder": (0.40, 0.45),
            "right_wrist": (0.35, 0.55),
        }
        flapping_frames.append(
            PoseFrame(t, {**base_pts, "left_wrist": (0.65 + flap_dx, 0.50)})
        )
        calm_frames.append(
            PoseFrame(t, {**base_pts, "left_wrist": (0.65 + calm_dx, 0.50)})
        )

    flap_res = score_pose_sequence(flapping_frames, n_frames, duration_s, cfg)
    calm_res = score_pose_sequence(calm_frames, n_frames, duration_s, cfg)

    assert flap_res.completed is True
    assert flap_res.metrics["episode_count"] >= 1
    assert 2.5 <= float(flap_res.metrics["dominant_freq_hz"]) <= 3.5
    assert flap_res.risk_score is not None and flap_res.risk_score > 50.0

    assert calm_res.completed is True
    assert calm_res.metrics["episode_count"] == 0
    assert calm_res.risk_score == 0.0


def test_openpose_body25_adapter_detects_stimming() -> None:
    cfg = load_config().tasks["stimming"]
    fps = 30.0
    n_frames = 240  # 8 seconds
    arr = np.zeros((n_frames, 25, 3), dtype=np.float32)
    for t_idx in range(n_frames):
        t = t_idx / fps
        arr[t_idx, 0] = [320.0, 120.0, 0.9]  # Nose
        arr[t_idx, 2] = [270.0, 180.0, 0.9]  # RShoulder
        arr[t_idx, 5] = [370.0, 180.0, 0.9]  # LShoulder (width = 100 px)
        arr[t_idx, 7] = [390.0 + 40.0 * math.sin(2.0 * math.pi * 2.5 * t), 210.0, 0.9]
        arr[t_idx, 4] = [250.0, 210.0, 0.9]

    frames = pose_frames_from_openpose_body25(arr, fps=fps)
    res = score_pose_sequence(frames, n_frames, n_frames / fps, cfg)
    assert res.completed is True
    assert res.metrics["episode_count"] >= 1
    assert 2.0 <= float(res.metrics["dominant_freq_hz"]) <= 3.0


def test_stimming_rejects_profile_collapse_and_pose_swap_outliers() -> None:
    cfg = load_config().tasks["stimming"]
    fps = 15.0
    duration_s = 6.0
    n_frames = int(fps * duration_s)

    # Profile turn collapses shoulder width to 0.005 while hip/nose preserve torso scale,
    # combined with a smooth non-cyclic reach rather than 1.5-6.0 Hz flapping.
    profile_frames: list[PoseFrame] = []
    # Transient 1-frame pose swaps across the room on a calm standing person.
    swap_frames: list[PoseFrame] = []
    for idx in range(n_frames):
        t = idx / fps
        sw = 0.005 if 20 <= idx <= 45 else 0.18
        reach_y = 0.50 + 0.06 * math.sin(2.0 * math.pi * 0.4 * t)
        profile_frames.append(
            PoseFrame(
                t,
                {
                    "nose": (0.50, 0.25),
                    "left_shoulder": (0.50 - 0.5 * sw, 0.42),
                    "right_shoulder": (0.50 + 0.5 * sw, 0.42),
                    "left_hip": (0.48, 0.68),
                    "right_hip": (0.52, 0.68),
                    "left_wrist": (0.54, reach_y),
                    "right_wrist": (0.46, 0.56),
                },
            )
        )

        # Every 6th frame (2.5 Hz) flickers to a background person across the frame
        cx = 0.85 if (idx % 6 == 0) else 0.30
        swap_frames.append(
            PoseFrame(
                t,
                {
                    "nose": (cx, 0.28),
                    "left_shoulder": (cx + 0.09, 0.42),
                    "right_shoulder": (cx - 0.09, 0.42),
                    "left_wrist": (cx + 0.11, 0.55),
                    "right_wrist": (cx - 0.11, 0.55),
                },
            )
        )

    prof_res = score_pose_sequence(profile_frames, n_frames, duration_s, cfg)
    swap_res = score_pose_sequence(swap_frames, n_frames, duration_s, cfg)

    assert prof_res.completed is True
    assert prof_res.metrics["episode_count"] == 0
    assert prof_res.risk_score == 0.0

    assert swap_res.completed is True
    assert swap_res.metrics["episode_count"] == 0
    assert swap_res.risk_score == 0.0


def test_audio_response_latency_and_prosody_from_wav(tmp_path: Path) -> None:
    cfg = {**load_config().tasks["audio"], "vad_backend": "rms"}
    sr = 16000
    duration_s = 5.0
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    rng = np.random.default_rng(42)

    # Low ambient room floor + expressive variable-pitch voice starting at 1.9 s (900ms after 1.0s cue)
    signal = rng.normal(0.0, 0.002, size=len(t)).astype(np.float32)
    voice_mask = (t >= 1.9) & (t <= 3.4)
    f0_sweep = 260.0 + 80.0 * np.sin(2.0 * math.pi * 1.2 * (t[voice_mask] - 1.9))
    phase = 2.0 * math.pi * np.cumsum(f0_sweep) / sr
    signal[voice_mask] += (0.25 * np.sin(phase) + 0.08 * np.sin(2.0 * phase)).astype(np.float32)

    wav_path = tmp_path / "sample_child.wav"
    sf.write(str(wav_path), signal, sr)

    fast_res = analyze_audio_file(wav_path, cfg, target_sr=sr, stimulus_onset_ms=1000.0)
    assert fast_res.completed is True
    assert fast_res.metrics["responded"] is True
    assert 800.0 <= float(fast_res.metrics["response_latency_ms"]) <= 1100.0
    assert float(fast_res.metrics["f0_iqr_hz"]) > 30.0
    assert fast_res.risk_score is not None and fast_res.risk_score < 25.0

    # No response within timeout when cue occurs at 3.8 s on silence tail
    silent_tail = rng.normal(0.0, 0.002, size=int(sr * 5.0)).astype(np.float32)
    no_resp_res = analyze_audio_signal(silent_tail, sr, cfg, stimulus_onset_ms=1000.0)
    assert no_resp_res.completed is True
    assert no_resp_res.metrics["responded"] is False
    assert no_resp_res.risk_score is not None and no_resp_res.risk_score > 70.0


def test_balance_beam_sway_and_step_off() -> None:
    cfg = load_config().tasks["balance"]
    steady_frames: list[PoseFrame] = []
    unstable_frames: list[PoseFrame] = []

    for i in range(60):
        t = i * 0.1
        steady_frames.append(
            PoseFrame(
                t,
                {
                    "left_shoulder": (0.56, 0.30),
                    "right_shoulder": (0.44, 0.30),
                    "left_hip": (0.54, 0.55),
                    "right_hip": (0.46, 0.55),
                    "left_wrist": (0.60, 0.50),
                    "right_wrist": (0.40, 0.50),
                    "left_ankle": (0.52, 0.85),
                    "right_ankle": (0.48, 0.85),
                },
            )
        )
        sway = 0.10 * math.sin(2.0 * math.pi * 0.8 * t)
        step_x = 0.72 if i in (15, 16, 35, 36) else 0.52 + sway
        unstable_frames.append(
            PoseFrame(
                t,
                {
                    "left_shoulder": (0.56 + sway, 0.28),
                    "right_shoulder": (0.44 + sway, 0.33),
                    "left_hip": (0.54 + sway, 0.55),
                    "right_hip": (0.46 + sway, 0.55),
                    "left_wrist": (0.72 + sway, 0.45),
                    "right_wrist": (0.28 + sway, 0.45),
                    "left_ankle": (step_x, 0.85),
                    "right_ankle": (0.48 + sway, 0.85),
                },
            )
        )

    steady_res = score_balance_sequence(steady_frames, 60, 6.0, cfg)
    unstable_res = score_balance_sequence(unstable_frames, 60, 6.0, cfg)

    assert steady_res.completed is True
    assert steady_res.metrics["step_off_count"] == 0
    assert steady_res.risk_score is not None and steady_res.risk_score < 10.0

    assert unstable_res.completed is True
    assert int(unstable_res.metrics["step_off_count"]) >= 2
    assert unstable_res.risk_score is not None and unstable_res.risk_score > 60.0


def test_mediapipe_video_pipeline_e2e_and_session_save(tmp_path: Path) -> None:
    cfg = load_config()
    if not cfg.models.face_landmarker_path.is_file() or not cfg.models.pose_landmarker_path.is_file():
        pytest.skip("MediaPipe .task bundles not present locally.")

    video_path = tmp_path / "blank_clip.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(35):
        writer.write(frame)
    writer.release()

    # Should run end-to-end cleanly without crashes and return completed=False on blank video
    gaze_res = analyze_gaze_video(video_path, cfg.models.face_landmarker_path, cfg.tasks["gaze"])
    stim_res = analyze_stimming_video(video_path, cfg.models.pose_landmarker_path, cfg.tasks["stimming"])
    bal_res = analyze_balance_video(video_path, cfg.models.pose_landmarker_path, cfg.tasks["balance"])

    chime_path = generate_chime_wav(tmp_path / "chime.wav", sample_rate=16000)
    assert chime_path.is_file()

    sr = 16000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
    voiced = (0.25 * np.sin(2.0 * np.pi * (240.0 + 40.0 * np.sin(2.0 * np.pi * t)) * t)).astype(
        np.float32
    )
    wav_path = tmp_path / "voice_e2e.wav"
    sf.write(str(wav_path), voiced, sr)
    audio_res = analyze_audio_file(
        wav_path, {**cfg.tasks["audio"], "vad_backend": "rms"}, target_sr=sr
    )

    report, saved_path = finalize_and_save_session(
        {"gaze": gaze_res, "stimming": stim_res, "audio": audio_res, "balance": bal_res},
        cfg=cfg,
        child_id="TEST-E2E",
        age_years=3,
        source_mode="replay",
        sessions_dir=tmp_path / "sessions",
    )
    assert gaze_res.completed is False
    assert stim_res.completed is False
    assert bal_res.completed is False
    assert audio_res.completed is True
    assert saved_path.is_file()
    assert report.completed_count == 1


def test_preview_overlays_and_frame_callback_early_stop(tmp_path: Path) -> None:
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    gaze_img = draw_gaze_overlay(
        blank,
        iris_points_px=[(120, 100), (200, 100)],
        corner_points_px=[(110, 100), (130, 100)],
        on_screen=True,
        yaw_deg=3.5,
        elapsed_s=1.2,
        total_s=15.0,
    )
    pose_img = draw_pose_overlay(
        blank,
        {"left_shoulder": (0.6, 0.4), "right_shoulder": (0.4, 0.4), "left_wrist": (0.7, 0.6)},
        station_label="STIMMING",
        elapsed_s=2.0,
        total_s=15.0,
    )
    assert gaze_img.shape == blank.shape and not np.array_equal(gaze_img, blank)
    assert pose_img.shape == blank.shape and not np.array_equal(pose_img, blank)

    cfg = load_config()
    if not cfg.models.face_landmarker_path.is_file() or not cfg.models.pose_landmarker_path.is_file():
        pytest.skip("MediaPipe .task bundles not present locally.")

    video_path = tmp_path / "preview_stop.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    for _ in range(20):
        writer.write(blank)
    writer.release()

    gaze_frames_seen: list[np.ndarray] = []

    def _stop_after_three(frame_bgr: np.ndarray, _elapsed_s: float) -> bool:
        gaze_frames_seen.append(frame_bgr)
        return len(gaze_frames_seen) < 3

    analyze_gaze_video(
        video_path,
        cfg.models.face_landmarker_path,
        cfg.tasks["gaze"],
        frame_callback=_stop_after_three,
    )
    assert len(gaze_frames_seen) == 3

    pose_frames_seen: list[np.ndarray] = []

    def _stop_pose_after_two(frame_bgr: np.ndarray, _elapsed_s: float) -> bool:
        pose_frames_seen.append(frame_bgr)
        return len(pose_frames_seen) < 2

    analyze_stimming_video(
        video_path,
        cfg.models.pose_landmarker_path,
        cfg.tasks["stimming"],
        frame_callback=_stop_pose_after_two,
    )
    assert len(pose_frames_seen) == 2


def test_open_camera_capture_selects_dshow_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from senseguard.capture import video_stream

    seen_calls: list[tuple[int, int | None]] = []

    class _FakeCap:
        def isOpened(self) -> bool:
            return True

        def release(self) -> None:
            pass

    def _fake_capture(idx: int, api: int | None = None) -> _FakeCap:
        seen_calls.append((idx, api))
        return _FakeCap()

    monkeypatch.setattr(video_stream.sys, "platform", "win32")
    monkeypatch.setattr(video_stream.cv2, "VideoCapture", _fake_capture)
    video_stream.open_camera_capture(0)
    assert seen_calls == [(0, cv2.CAP_DSHOW)]

    seen_calls.clear()
    monkeypatch.setattr(video_stream.sys, "platform", "linux")
    video_stream.open_camera_capture(0)
    assert seen_calls == [(0, cv2.CAP_V4L2)]

    seen_calls.clear()
    monkeypatch.setattr(video_stream.sys, "platform", "darwin")
    video_stream.open_camera_capture(0)
    assert seen_calls == [(0, None)]


def test_live_camera_service_and_model_switching(monkeypatch: pytest.MonkeyPatch) -> None:
    from senseguard.capture import live_service

    cfg = load_config()
    if not cfg.models.face_landmarker_path.is_file() or not cfg.models.pose_landmarker_path.is_file():
        pytest.skip("MediaPipe .task bundles not present locally.")

    class _FakeLiveCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeLiveCap()
    monkeypatch.setattr(live_service, "open_camera_capture", lambda _idx: fake_cap)

    svc = live_service.LiveCameraService()
    runner = live_service.ActiveModelRunner()
    try:
        svc.ensure_running(0)
        got = svc.get_latest_frame(timeout_s=2.0)
        assert got is not None
        _seq, frame = got

        # Switch across modes while keeping single active detector invariant
        img_prev, s_prev, _ = runner.process_frame("preview", frame, cfg)
        assert img_prev.shape == frame.shape and s_prev is None
        assert runner.active_kind == "none"

        img_gaze, _, _ = runner.process_frame("gaze", frame, cfg, elapsed_s=0.1, total_s=5.0)
        assert img_gaze.shape == frame.shape
        assert runner.active_kind == "gaze"

        img_stim, _, _ = runner.process_frame("stimming", frame, cfg, elapsed_s=0.2, total_s=5.0)
        assert img_stim.shape == frame.shape
        assert runner.active_kind == "pose"

        img_bal, _, _ = runner.process_frame("balance", frame, cfg, elapsed_s=0.3, total_s=5.0)
        assert img_bal.shape == frame.shape
        assert runner.active_kind == "pose"
    finally:
        runner.close()
        svc.stop()

    assert fake_cap.released is True


def test_jpeg_preview_callback_and_trial_buffer() -> None:
    import importlib.util
    import types
    from senseguard.capture.live_service import LiveTrialBuffer

    if importlib.util.find_spec("streamlit") and importlib.util.find_spec("pandas"):
        from senseguard.dashboard.app import _encode_preview_jpeg, _make_replay_preview_callback

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        jpg = _encode_preview_jpeg(frame)
        assert jpg[:2] == b"\xff\xd8"

        calls: list[tuple[str, object]] = []
        stub = types.SimpleNamespace(
            image=lambda data, **kw: calls.append(("img", (len(data), kw.get("output_format")))),
            caption=lambda text: calls.append(("cap", text)),
        )
        cb = _make_replay_preview_callback(stub, stub, min_interval_s=0.0)
        cb(frame, 1.0)
        assert calls[0][0] == "img" and calls[0][1][1] == "JPEG"

    cfg = load_config()
    buf = LiveTrialBuffer(station="gaze", duration_s=5.0)
    buf.append(None)
    res = buf.finalize(cfg)
    assert res.task_name == "gaze"
    assert res.completed is False


def test_audio_capture_level_callback_and_cue_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sounddevice as sd
    from senseguard.capture import audio_io

    chime = generate_chime_wav(tmp_path / "cue.wav", sample_rate=16000)
    played: list[int] = []
    monkeypatch.setattr(audio_io.sd, "play", lambda data, **_kw: played.append(len(data)))
    monkeypatch.setattr(audio_io.sd, "stop", lambda: None)

    class _FakeStream:
        def __init__(self, *, samplerate: int, callback: object, **_kw: object) -> None:
            self.sr = samplerate
            self.cb = callback

        def __enter__(self) -> _FakeStream:
            chunk = np.full((8000, 1), 0.1, dtype=np.float32)  # 0.5s chunks
            for _ in range(4):
                try:
                    self.cb(chunk, len(chunk), None, None)
                except sd.CallbackStop:
                    break
            return self

        def __exit__(self, *_args: object) -> None:
            pass

    monkeypatch.setattr(audio_io.sd, "InputStream", _FakeStream)

    events: list[tuple[float, float, bool]] = []
    cap = audio_io.record_with_prompt(
        record_duration_s=1.5,
        pre_cue_silence_s=0.5,
        prompt_wav_path=chime,
        sample_rate=16000,
        level_callback=lambda el, rms, cue: events.append((el, rms, cue)),
    )
    assert cap.stimulus_onset_ms == pytest.approx(500.0)
    assert len(played) == 1
    assert len(events) >= 1
    assert events[-1][2] is True
    assert events[-1][1] == pytest.approx(0.1, abs=1e-3)


def test_audio_uses_avsrt_calibrator_when_present(tmp_path: Path) -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = {**load_config().tasks["audio"], "vad_backend": "rms"}
    X = np.array([[0.9], [1.0], [1.1], [2.5], [3.0], [3.75]])
    y = np.array([0, 0, 0, 1, 1, 1])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    cal_path = tmp_path / "cal.joblib"
    joblib.dump(
        {
            "model_1d": pipe,
            "p_at_nt_baseline": float(pipe.predict_proba([[1.0]])[0, 1]),
            "n_subjects": 6,
        },
        cal_path,
    )

    sr = 16000
    t = np.linspace(0.0, 4.0, int(sr * 4.0), endpoint=False)
    sig_fast = np.full(len(t), 0.001, dtype=np.float32)
    sig_slow = np.full(len(t), 0.001, dtype=np.float32)
    sig_fast[(t >= 1.9) & (t <= 2.6)] = 0.2 * np.sin(2.0 * np.pi * 260.0 * t[(t >= 1.9) & (t <= 2.6)])
    sig_slow[(t >= 3.2) & (t <= 3.9)] = 0.2 * np.sin(2.0 * np.pi * 260.0 * t[(t >= 3.2) & (t <= 3.9)])

    r_fast = analyze_audio_signal(sig_fast, sr, cfg, stimulus_onset_ms=1000.0, calibrator_path=cal_path)
    r_slow = analyze_audio_signal(sig_slow, sr, cfg, stimulus_onset_ms=1000.0, calibrator_path=cal_path)
    assert "rt_calibrator" in r_fast.metrics
    assert float(r_slow.metrics["latency_risk"]) > float(r_fast.metrics["latency_risk"])


def test_balance_ignores_steady_walking_translation() -> None:
    cfg = load_config().tasks["balance"]
    frames: list[PoseFrame] = []
    for i in range(60):
        t = i * 0.1
        cx = 0.25 + 0.50 * (i / 59.0)
        frames.append(
            PoseFrame(
                t,
                {
                    "left_shoulder": (cx + 0.06, 0.30),
                    "right_shoulder": (cx - 0.06, 0.30),
                    "left_hip": (cx + 0.04, 0.55),
                    "right_hip": (cx - 0.04, 0.55),
                    "left_wrist": (cx + 0.09, 0.50),
                    "right_wrist": (cx - 0.09, 0.50),
                    "left_ankle": (cx + 0.03, 0.85),
                    "right_ankle": (cx - 0.03, 0.85),
                },
            )
        )
    res = score_balance_sequence(frames, 60, 6.0, cfg)
    assert res.completed is True
    assert res.metrics["step_off_count"] == 0
    assert res.risk_score is not None and res.risk_score < 20.0


def test_stimming_head_banging_vertical_nose_and_calibrator(tmp_path: Path) -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = load_config().tasks["stimming"]
    X = np.array([[0.0] * 6, [0.05] * 6, [0.4, 0.2, 0.1, 0.6, 0.6, 0.8], [0.8, 0.4, 0.3, 0.8, 0.8, 1.2]])
    y = np.array([0, 0, 1, 1])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    cal_path = tmp_path / "stim_cal.joblib"
    joblib.dump(
        {
            "model": pipe,
            "p_zero": float(pipe.predict_proba(np.zeros((1, 6)))[0, 1]),
            "p_high": float(pipe.predict_proba(X[-1:])[0, 1]),
        },
        cal_path,
    )

    fps = 15.0
    duration_s = 8.0
    n_frames = int(fps * duration_s)
    hb_frames: list[PoseFrame] = []
    calm_frames: list[PoseFrame] = []
    for idx in range(n_frames):
        t = idx / fps
        dy = 0.09 * math.sin(2.0 * math.pi * 2.5 * t) if 1.0 <= t <= 6.0 else 0.0
        base = {
            "left_shoulder": (0.60, 0.48),
            "right_shoulder": (0.40, 0.48),
            "left_wrist": (0.62, 0.65),
            "right_wrist": (0.38, 0.65),
        }
        hb_frames.append(PoseFrame(t, {**base, "nose": (0.50, 0.32 + dy)}))
        calm_frames.append(PoseFrame(t, {**base, "nose": (0.50, 0.32)}))

    hb_res = score_pose_sequence(hb_frames, n_frames, duration_s, cfg, calibrator_path=cal_path)
    calm_res = score_pose_sequence(calm_frames, n_frames, duration_s, cfg, calibrator_path=cal_path)
    assert hb_res.completed is True
    assert hb_res.metrics["episode_count"] >= 1
    assert "stimming_calibrator_prob" in hb_res.metrics
    assert hb_res.risk_score is not None and hb_res.risk_score > 50.0
    assert calm_res.completed is True and calm_res.risk_score == 0.0


def test_dream_pose_adapter_detects_stimming_and_filters_confidence() -> None:
    cfg = load_config().tasks["stimming"]
    fps = 25.0
    n_frames = 200  # 8 seconds
    xs_lw = [-150.0 + 70.0 * math.sin(2.0 * math.pi * 2.5 * (i / fps)) for i in range(n_frames)]
    confs_lw = [0.0 if i < 5 else 1.0 for i in range(n_frames)]
    dream_session = {
        "frame_rate": fps,
        "skeleton": {
            "head": {"x": [0.0] * n_frames, "y": [-220.0] * n_frames, "confidence": [1.0] * n_frames},
            "sholder_left": {"x": [-100.0] * n_frames, "y": [-400.0] * n_frames, "confidence": [1.0] * n_frames},
            "sholder_right": {"x": [100.0] * n_frames, "y": [-400.0] * n_frames, "confidence": [1.0] * n_frames},
            "wrist_left": {"x": xs_lw, "y": [-550.0] * n_frames, "confidence": confs_lw},
            "wrist_right": {"x": [140.0] * n_frames, "y": [-550.0] * n_frames, "confidence": [1.0] * n_frames},
        },
    }
    frames, total, dur = pose_frames_from_dream_session(dream_session, min_confidence=0.5)
    assert total == n_frames
    assert dur == pytest.approx((n_frames - 1) / fps)
    # First 5 frames had confidence 0.0 for left_wrist -> excluded from points
    assert "left_wrist" not in frames[0].points
    assert "left_wrist" in frames[10].points
    # Vertical axis negated (+y up -> -y down for OpenCV/MediaPipe alignment)
    assert frames[10].points["nose"][1] == pytest.approx(220.0)

    res = score_pose_sequence(frames, total, dur, cfg, calibrator_path="")
    assert res.completed is True
    assert res.metrics["episode_count"] >= 1
    assert 2.0 <= float(res.metrics["dominant_freq_hz"]) <= 3.0


def test_portable_json_calibrators_match_joblib_exact() -> None:
    import joblib
    from senseguard.config import project_root
    from senseguard.modules.calibrator_io import load_calibrator

    models_dir = project_root() / "models"
    specs = [
        ("gaze_calibrator", "model_1d", [[0.25], [0.60], [0.85]]),
        ("stimming_calibrator", "model", [[0.0] * 6, [0.5, 0.25, 0.15, 0.6, 0.6, 1.0]]),
        ("audio_rt_calibrator", "model_1d", [[1.0], [1.8], [3.75]]),
        ("balance_calibrator", "model", [[165.0, 10.0, 0.95, 0.25], [132.0, 28.0, 0.68, 0.52]]),
    ]
    for stem, mkey, probes in specs:
        js_path = models_dir / f"{stem}.json"
        jb_path = models_dir / f"{stem}.joblib"
        if not js_path.is_file() or not jb_path.is_file():
            pytest.skip(f"Calibrator pair missing for {stem}")
        js_cal = load_calibrator(js_path, model_key=mkey)
        jb_cal = joblib.load(jb_path)
        assert js_cal is not None
        p_js = js_cal[mkey].predict_proba(probes)[:, 1]
        p_jb = jb_cal[mkey].predict_proba(probes)[:, 1]
        assert np.allclose(p_js, p_jb, atol=1e-12)


def test_audio_chime_echo_blanking_prevents_false_zero_latency(tmp_path: Path) -> None:
    cfg = {**load_config().tasks["audio"], "vad_backend": "rms"}
    sr = 16000
    chime_path = generate_chime_wav(tmp_path / "cue.wav", sample_rate=sr)
    chime_audio, _ = sf.read(str(chime_path), dtype="float32")
    rng = np.random.default_rng(12)

    # Silence buffer with acoustic chime leakage right at t0 = 1.0 s (450 ms duration)
    buf = rng.normal(0.0, 0.002, size=sr * 5).astype(np.float32)
    buf[sr : sr + len(chime_audio)] += chime_audio

    # Without echo blanking, the chime itself falsely triggers response_latency_ms ~ 0
    unmasked = analyze_audio_signal(buf, sr, cfg, stimulus_onset_ms=1000.0, cue_duration_ms=0.0)
    assert unmasked.metrics["responded"] is True

    # With echo blanking (cue_duration_ms=450.0 + 80 ms guard), silence after chime stays non-responsive
    masked = analyze_audio_signal(buf, sr, cfg, stimulus_onset_ms=1000.0, cue_duration_ms=450.0)
    assert masked.completed is True
    assert masked.metrics["responded"] is False
    assert float(masked.metrics["latency_risk"]) == pytest.approx(100.0)
    assert float(masked.metrics["chime_echo_blank_end_ms"]) == pytest.approx(1530.0)


def test_silero_vad_rejects_clap_detects_speech_and_falls_back(tmp_path: Path) -> None:
    import io
    import zipfile
    import librosa
    from senseguard.config import project_root

    cfg = load_config()
    audio_cfg = cfg.tasks["audio"]
    sr = 16000
    rng = np.random.default_rng(99)

    # Loud non-speech broadband noise burst (clap/chair scrape) at 1.8 s
    clap_buf = rng.normal(0.0, 0.002, size=sr * 5).astype(np.float32)
    clap_buf[int(1.8 * sr) : int(2.1 * sr)] += rng.normal(0.0, 0.22, size=int(0.3 * sr)).astype(np.float32)

    # Fallback when ONNX file does not exist -> rms_fallback
    fb_res = analyze_audio_signal(
        clap_buf,
        sr,
        audio_cfg,
        stimulus_onset_ms=1000.0,
        cue_duration_ms=450.0,
        silero_model_path=tmp_path / "missing_silero.onnx",
    )
    assert fb_res.metrics["vad_backend_used"] == "rms_fallback"
    assert fb_res.metrics["responded"] is True

    if not cfg.models.silero_vad_path.is_file():
        pytest.skip("silero_vad.onnx not present locally.")

    # With Silero VAD ONNX enabled, the loud non-speech clap is rejected
    sil_clap = analyze_audio_signal(
        clap_buf,
        sr,
        audio_cfg,
        stimulus_onset_ms=1000.0,
        cue_duration_ms=450.0,
        silero_model_path=cfg.models.silero_vad_path,
    )
    assert sil_clap.metrics["vad_backend_used"] == "silero_onnx"
    assert sil_clap.metrics["responded"] is False

    # If local Zenodo child speech zip is available, verify real young-child voice IS detected post-chime
    zen_zip = project_root() / "data" / "datasets" / "zenodo_child_speech" / "english_children.zip"
    if zen_zip.is_file():
        with zipfile.ZipFile(zen_zip) as zf:
            first_wav = next(n for n in zf.namelist() if n.lower().endswith(".wav"))
            child_y, child_sr = sf.read(io.BytesIO(zf.read(first_wav)), dtype="float32", always_2d=True)
        child_mono = child_y.mean(axis=1)
        if child_sr != sr:
            child_mono = librosa.resample(child_mono, orig_sr=child_sr, target_sr=sr).astype(np.float32)
        speech_buf = rng.normal(0.0, 0.002, size=sr * 5).astype(np.float32)
        seg = child_mono[: min(len(child_mono), int(2.0 * sr))]
        speech_buf[int(1.8 * sr) : int(1.8 * sr) + len(seg)] += seg

        sil_speech = analyze_audio_signal(
            speech_buf,
            sr,
            audio_cfg,
            stimulus_onset_ms=1000.0,
            cue_duration_ms=450.0,
            silero_model_path=cfg.models.silero_vad_path,
        )
        assert sil_speech.completed is True
        assert sil_speech.metrics["vad_backend_used"] == "silero_onnx"
        assert sil_speech.metrics["responded"] is True
        assert 750.0 <= float(sil_speech.metrics["response_latency_ms"]) <= 1250.0


def test_hdmi_stimulus_targets_and_graceful_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from senseguard.capture.stimulus import (
        HDMIStimulusController,
        generate_calibration_target_png,
        generate_default_stimulus_video,
    )

    for pt in ("center", "left", "right"):
        png = generate_calibration_target_png(pt, tmp_path / f"calib_{pt}.png")
        assert png.is_file() and png.stat().st_size > 1000

    vid = generate_default_stimulus_video(tmp_path / "stim.mp4", duration_s=1.0, fps=10)
    assert vid.is_file() and vid.stat().st_size > 1000

    ctrl = HDMIStimulusController(display_env=":0")
    monkeypatch.setattr(HDMIStimulusController, "detect_player", staticmethod(lambda: None))
    ok, msg = ctrl.show_calibration_point("center", tmp_path)
    assert ok is False
    assert "No external HDMI player" in msg
    ctrl.stop()


def test_simulated_session_evaluator_confusion_and_repeatability(tmp_path: Path) -> None:
    import importlib.util
    from senseguard.config import project_root
    from senseguard.schemas import TaskResult

    eval_script = project_root() / "scripts" / "eval_simulated_sessions.py"
    spec = importlib.util.spec_from_file_location("eval_simulated_sessions", eval_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = load_config()
    sessions_dir = tmp_path / "sim_sessions"
    cases = [
        ("low_t1", 15.0, "Low Risk"),
        ("low_t2", 22.0, "Low Risk"),
        ("med_t1", 48.0, "Medium Risk"),
        ("high_t1", 82.0, "High Risk"),
    ]
    manifest_lines = ["session_id,expected_band,lighting,distance_m,ambient_db"]
    for sid, score, band in cases:
        tasks = {
            t: TaskResult(task_name=t, completed=True, risk_score=score, confidence=0.95, duration_s=15.0)
            for t in ("gaze", "stimming", "audio", "balance")
        }
        finalize_and_save_session(
            tasks, cfg=cfg, child_id="SIM", age_years=4, session_name=sid, sessions_dir=sessions_dir
        )
        manifest_lines.append(f"{sid},{band},normal,1.0,45")

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("\n".join(manifest_lines), encoding="utf-8")
    summary = mod.evaluate_simulated_sessions(sessions_dir, manifest_csv=manifest)
    assert summary["n_evaluated"] == 4
    assert summary["accuracy"] == pytest.approx(1.0)
    assert summary["macro_f1"] == pytest.approx(1.0)
    assert summary["repeatability"]["Low Risk"]["n"] == 2
    assert summary["station_completion_rate"]["balance"] == pytest.approx(1.0)


def test_dryad_kinect_adapter_and_balance_calibrator_blending() -> None:
    from senseguard.config import project_root
    from senseguard.modules.pose_utils import pose_frames_from_kinect_v2_xlsx

    cfg = load_config().tasks["balance"]
    cal_path = project_root() / "models" / "balance_calibrator.json"
    if not cal_path.is_file():
        pytest.skip("balance_calibrator.json not present locally.")

    # Synthetic relaxed arms straight down (elbow ~175 deg, wrist below hip) vs high-guard flexed asymmetric arms
    relaxed_frames: list[PoseFrame] = []
    guarded_frames: list[PoseFrame] = []
    for i in range(30):
        t = i * 0.1
        base = {
            "left_shoulder": (0.58, 0.30),
            "right_shoulder": (0.42, 0.30),
            "left_hip": (0.55, 0.55),
            "right_hip": (0.45, 0.55),
            "left_ankle": (0.53, 0.85),
            "right_ankle": (0.47, 0.85),
        }
        relaxed_frames.append(
            PoseFrame(
                t,
                {
                    **base,
                    "left_elbow": (0.59, 0.43),
                    "right_elbow": (0.41, 0.43),
                    "left_wrist": (0.60, 0.56),
                    "right_wrist": (0.40, 0.56),
                },
            )
        )
        dx = 0.06 * math.sin(2.0 * math.pi * 0.7 * t)
        guarded_frames.append(
            PoseFrame(
                t,
                {
                    **base,
                    "left_elbow": (0.64 + dx, 0.42),
                    "right_elbow": (0.37, 0.42),
                    "left_wrist": (0.60 + 2.0 * dx, 0.36),
                    "right_wrist": (0.35, 0.50),
                },
            )
        )

    res_rel = score_balance_sequence(relaxed_frames, 30, 3.0, cfg, calibrator_path=cal_path)
    res_grd = score_balance_sequence(guarded_frames, 30, 3.0, cfg, calibrator_path=cal_path)
    assert res_rel.completed and res_grd.completed
    assert "dryad_gait_asd_prob" in res_rel.metrics
    assert float(res_grd.metrics["dryad_gait_asd_prob"]) > float(res_rel.metrics["dryad_gait_asd_prob"])
    assert res_grd.risk_score is not None and res_rel.risk_score is not None
    assert res_grd.risk_score > res_rel.risk_score

    # If local Dryad dataset exists, verify real Kinect v2 xlsx adapter parses cleanly
    sample_xlsx = project_root() / "data" / "datasets" / "dryad_kinect" / "Dataset" / "Typical" / "1" / "video" / "8.xlsx"
    if sample_xlsx.is_file():
        k_frames, k_tot, k_dur = pose_frames_from_kinect_v2_xlsx(sample_xlsx)
        assert k_tot >= 20 and len(k_frames) == k_tot and k_dur > 0.5
        assert "left_elbow" in k_frames[0].points and "left_ankle" in k_frames[0].points
        k_res = score_balance_sequence(k_frames, k_tot, k_dur, cfg, calibrator_path=cal_path)
        assert k_res.completed is True and "dryad_gait_asd_prob" in k_res.metrics


def test_audio_dual_model_json_parity() -> None:
    import joblib
    from senseguard.config import project_root
    from senseguard.modules.calibrator_io import load_calibrator

    jb_path = project_root() / "models" / "audio_rt_calibrator.joblib"
    js_path = project_root() / "models" / "audio_rt_calibrator.json"
    if not (jb_path.is_file() and js_path.is_file()):
        pytest.skip("audio_rt_calibrator artifacts not present locally.")

    jb = joblib.load(jb_path)
    js = load_calibrator(js_path, model_key="model_1d")
    assert js is not None and "model_1d" in js and "model_3d" in js

    for x1 in ([[1.0]], [[1.8]], [[3.5]]):
        p_jb = float(jb["model_1d"].predict_proba(x1)[0, 1])
        p_js = float(js["model_1d"].predict_proba(x1)[0, 1])
        assert abs(p_jb - p_js) < 1e-12

    for x3 in ([[1.0, 0.38, 0.0]], [[2.1, 0.95, 0.33]], [[3.75, 1.5, 1.0]]):
        p_jb = float(jb["model_3d"].predict_proba(x3)[0, 1])
        p_js = float(js["model_3d"].predict_proba(x3)[0, 1])
        assert abs(p_jb - p_js) < 1e-12


def test_audio_multichime_3d_latency_and_echo_blanking() -> None:
    cfg = {**load_config().tasks["audio"], "vad_backend": "rms"}
    sr = 16000
    duration_s = 15.0
    cues_s = (1.0, 5.5, 10.0)
    cues_ms = tuple(c * 1000.0 for c in cues_s)
    cue_dur_s = 0.45
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)

    def _build_trial(delays_s: list[float | None]) -> np.ndarray:
        rng = np.random.default_rng(123)
        sig = rng.normal(0.0, 0.002, size=len(t)).astype(np.float32)
        for c_s, d_s in zip(cues_s, delays_s, strict=True):
            # Embed loud 450ms chime at each cue to verify multi-chime echo blanking
            cm = (t >= c_s) & (t < c_s + cue_dur_s)
            tc = t[cm] - c_s
            sig[cm] += (0.30 * np.sin(2.0 * math.pi * 523.25 * tc)).astype(np.float32)
            if d_s is not None:
                vm = (t >= c_s + d_s) & (t < c_s + d_s + 0.9)
                f0 = 250.0 + 60.0 * np.sin(2.0 * math.pi * 1.4 * (t[vm] - (c_s + d_s)))
                ph = 2.0 * math.pi * np.cumsum(f0) / sr
                sig[vm] += (0.24 * np.sin(ph) + 0.08 * np.sin(2.0 * ph)).astype(np.float32)
        return sig

    # 1. Fast consistent 3/3 response
    fast_res = analyze_audio_signal(
        _build_trial([0.65, 0.70, 0.72]),
        sr,
        cfg,
        stimulus_onsets_ms=cues_ms,
        cue_duration_ms=cue_dur_s * 1000.0,
    )
    assert fast_res.completed is True
    assert fast_res.metrics["cue_count"] == 3
    assert fast_res.metrics["responded_count"] == 3
    assert float(fast_res.metrics["miss_rate"]) == pytest.approx(0.0)
    assert float(fast_res.metrics["latency_risk"]) == pytest.approx(0.0)
    assert "3D" in str(fast_res.metrics.get("rt_calibrator", ""))

    # 2. Uniformly slow 3/3 response must NOT be masked by collinear 3D weights
    slow_res = analyze_audio_signal(
        _build_trial([2.25, 2.25, 2.25]),
        sr,
        cfg,
        stimulus_onsets_ms=cues_ms,
        cue_duration_ms=cue_dur_s * 1000.0,
    )
    assert slow_res.completed is True
    assert slow_res.metrics["responded_count"] == 3
    assert float(slow_res.metrics["latency_risk"]) > 65.0

    # 3. Erratic + 1 missed cue
    erratic_res = analyze_audio_signal(
        _build_trial([0.75, 2.25, None]),
        sr,
        cfg,
        stimulus_onsets_ms=cues_ms,
        cue_duration_ms=cue_dur_s * 1000.0,
    )
    assert erratic_res.completed is True
    assert erratic_res.metrics["responded_count"] == 2
    assert float(erratic_res.metrics["miss_rate"]) == pytest.approx(1.0 / 3.0, abs=0.01)
    assert float(erratic_res.metrics["response_latency_iqr_ms"]) > 500.0
    assert float(erratic_res.metrics["latency_risk"]) > 35.0

    # 4. All 3 chimes missed (loud chimes alone must NOT self-trigger any response)
    miss_res = analyze_audio_signal(
        _build_trial([None, None, None]),
        sr,
        cfg,
        stimulus_onsets_ms=cues_ms,
        cue_duration_ms=cue_dur_s * 1000.0,
    )
    assert miss_res.completed is True
    assert miss_res.metrics["responded"] is False
    assert miss_res.metrics["responded_count"] == 0
    assert float(miss_res.metrics["miss_rate"]) == pytest.approx(1.0)
    assert float(miss_res.metrics["latency_risk"]) == pytest.approx(100.0)


def test_printable_2page_pdf_export_complete_and_partial() -> None:
    from senseguard.fusion.scoring import fuse_session
    from senseguard.reporting.pdf_export import render_session_pdf_bytes
    from senseguard.schemas import TaskResult

    cfg = load_config()
    full_tasks = {
        "gaze": TaskResult(
            "gaze",
            True,
            24.0,
            0.95,
            15.0,
            metrics={
                "social_gaze_ratio": 0.76,
                "aversion_count": 2,
                "longest_fixation_s": 6.2,
                "detection_ratio": 0.96,
                "calibrated": True,
                "figshare_asd_prob": 0.31,
            },
        ),
        "stimming": TaskResult(
            "stimming",
            True,
            42.5,
            0.90,
            15.0,
            metrics={
                "episode_count": 1,
                "stimming_duration_s": 3.0,
                "dominant_freq_hz": 2.6,
                "max_spectral_acf_product": 0.42,
                "stimming_calibrator_prob": 0.51,
                "detection_ratio": 0.92,
            },
        ),
        "audio": TaskResult(
            "audio",
            True,
            51.0,
            0.88,
            15.0,
            metrics={
                "vad_backend_used": "silero_onnx",
                "voiced_duration_s": 2.4,
                "f0_median_hz": 260.0,
                "f0_iqr_hz": 17.5,
                "cue_count": 3,
                "responded_count": 2,
                "miss_rate": 0.3333,
                "response_latency_ms": 1350.0,
                "response_latency_iqr_ms": 480.0,
                "trial_latencies_ms": "900, 1800",
                "latency_risk": 55.0,
                "prosody_risk": 18.6,
                "avsrt_asd_prob": 0.62,
            },
        ),
        "balance": TaskResult(
            "balance",
            True,
            29.5,
            0.91,
            15.0,
            metrics={
                "step_off_count": 1,
                "sway_std_norm": 0.082,
                "mean_shoulder_tilt_deg": 4.2,
                "elbow_angle_mean_deg": 152.0,
                "elbow_asym_mean_deg": 15.0,
                "dryad_gait_asd_prob": 0.36,
            },
        ),
    }

    rep_full = fuse_session(full_tasks, cfg.fusion, child_id="PDF-FULL", age_years=4, disclaimer=cfg.disclaimer)
    pdf_full = render_session_pdf_bytes(rep_full, low_max=cfg.fusion.low_max, medium_max=cfg.fusion.medium_max)
    assert pdf_full.startswith(b"%PDF-")
    assert len(pdf_full) > 20000
    assert (pdf_full.count(b"/Type /Page") - pdf_full.count(b"/Type /Pages")) == 2

    # Partial session (only 1 station completed, 1 failed, 2 omitted)
    partial_tasks = {
        "gaze": full_tasks["gaze"],
        "balance": TaskResult("balance", False, None, 0.1, 4.0, error_reason="No full body visible."),
    }
    rep_part = fuse_session(partial_tasks, cfg.fusion, child_id="PDF-PART", age_years=3, disclaimer=cfg.disclaimer)
    pdf_part = render_session_pdf_bytes(rep_part, low_max=cfg.fusion.low_max, medium_max=cfg.fusion.medium_max)
    assert pdf_part.startswith(b"%PDF-")
    assert (pdf_part.count(b"/Type /Page") - pdf_part.count(b"/Type /Pages")) == 2


def test_multiclass_taxonomy_and_stimming_subtypes() -> None:
    from senseguard.fusion.taxonomy import STATION_CITATIONS, classify_station_result
    from senseguard.schemas import TaskResult

    cfg = load_config().tasks["stimming"]
    # Arm-flapping 3 Hz sequence -> dominant_body_part == "arm_flapping"
    arm_frames = [
        PoseFrame(
            i / 15.0,
            {
                "left_shoulder": (0.40, 0.35),
                "right_shoulder": (0.60, 0.35),
                "left_wrist": (0.30, 0.45 + 0.12 * math.sin(2.0 * math.pi * 3.0 * (i / 15.0))),
                "right_wrist": (0.70, 0.45 + 0.12 * math.sin(2.0 * math.pi * 3.0 * (i / 15.0))),
                "nose": (0.50, 0.22),
            },
        )
        for i in range(90)
    ]
    head_frames = [
        PoseFrame(
            i / 15.0,
            {
                "left_shoulder": (0.40, 0.35),
                "right_shoulder": (0.60, 0.35),
                "left_wrist": (0.35, 0.55),
                "right_wrist": (0.65, 0.55),
                "nose": (0.50, 0.22 + 0.08 * math.sin(2.0 * math.pi * 2.5 * (i / 15.0))),
            },
        )
        for i in range(90)
    ]
    res_arm = score_pose_sequence(arm_frames, 90, 6.0, cfg)
    res_head = score_pose_sequence(head_frames, 90, 6.0, cfg)
    assert res_arm.completed and res_arm.metrics["dominant_body_part"] == "arm_flapping"
    assert res_head.completed and res_head.metrics["dominant_body_part"] == "head_bobbing"

    c_arm = classify_station_result("stimming", res_arm)
    c_head = classify_station_result("stimming", res_head)
    assert "Flapping" in c_arm.behavior_class
    assert "Head" in c_head.behavior_class
    assert "Bazarevsky" in c_arm.citation_short

    # Verify distinct classes + citations on gaze, audio, and balance
    c_gaze = classify_station_result(
        "gaze", TaskResult("gaze", True, 75.0, 0.9, 15.0, metrics={"social_gaze_ratio": 0.25})
    )
    assert c_gaze.behavior_class == "Marked Gaze Aversion" and "Cilia" in c_gaze.citation_short

    c_aud = classify_station_result(
        "audio",
        TaskResult(
            "audio",
            True,
            58.0,
            0.9,
            15.0,
            metrics={"cue_count": 3, "miss_rate": 0.33, "latency_risk": 62.0, "prosody_risk": 50.0},
        ),
    )
    assert "Combined" in c_aud.behavior_class and "Crosse" in c_aud.citation_short

    c_bal = classify_station_result(
        "balance",
        TaskResult("balance", True, 55.0, 0.9, 15.0, metrics={"step_off_count": 3}),
    )
    assert "Step-Off" in c_bal.behavior_class and "AbdulRahman" in c_bal.citation_short
    assert "Baltrusaitis" in STATION_CITATIONS["fusion"]["short"]


def test_degree_verified_gaze_calibration_pass_and_reject() -> None:
    from senseguard.modules.gaze import verify_calibration_step

    cfg = load_config().tasks["gaze"]
    center_obs = [GazeFrameObservation(i * 0.1, 0.50, 0.50, 1.0, 0.0) for i in range(10)]
    tiny_turn = [GazeFrameObservation(i * 0.1, 0.48, 0.50, 3.0, 0.0) for i in range(10)]
    left_obs = [GazeFrameObservation(i * 0.1, 0.36, 0.50, -14.5, 0.0) for i in range(10)]
    same_side_right = [GazeFrameObservation(i * 0.1, 0.37, 0.50, -13.0, 0.0) for i in range(10)]
    right_obs = [GazeFrameObservation(i * 0.1, 0.64, 0.50, 16.0, 0.0) for i in range(10)]

    ok_c, cy, _ = verify_calibration_step("center", center_obs, target_yaw_deg=15.0)
    assert ok_c is True and abs(cy - 1.0) < 0.2

    ok_bad, _, msg_bad = verify_calibration_step("left", tiny_turn, center_yaw_deg=cy, target_yaw_deg=15.0)
    assert ok_bad is False and "too small" in msg_bad

    ok_l, ly, _ = verify_calibration_step("left", left_obs, center_yaw_deg=cy, target_yaw_deg=15.0)
    assert ok_l is True and ly < -10.0

    ok_dup, _, msg_dup = verify_calibration_step(
        "right", same_side_right, center_yaw_deg=cy, target_yaw_deg=15.0, other_side_rel_yaw_deg=ly
    )
    assert ok_dup is False and "same direction" in msg_dup

    ok_r, ry, _ = verify_calibration_step(
        "right", right_obs, center_yaw_deg=cy, target_yaw_deg=15.0, other_side_rel_yaw_deg=ly
    )
    assert ok_r is True and ry > 10.0

    prof = calibrate_from_observations(center_obs, left_obs, right_obs, target_yaw_deg=15.0)
    assert prof.calibrated is True and prof.degree_verified is True
    res = score_gaze_observations(center_obs, 10, 1.0, prof, cfg)
    assert res.completed and res.metrics["degree_verified"] is True


def test_risk_gauge_png_and_excel_3sheet_upsert(tmp_path: Path) -> None:
    from openpyxl import load_workbook
    from senseguard.reporting.excel_export import (
        DEFAULT_EXCEL_FILENAME,
        render_session_excel_bytes,
        upsert_session_to_excel,
    )
    from senseguard.reporting.gauge import render_risk_gauge_png
    from senseguard.schemas import TaskResult

    for sc, band in ((18.5, "Low Risk"), (48.0, "Medium Risk"), (82.0, "High Risk"), (None, "Incomplete")):
        png = render_risk_gauge_png(sc, band, subtitle="test")
        assert png.startswith(b"\x89PNG") and len(png) > 8000

    cfg = load_config()
    tasks_a = {
        "gaze": TaskResult("gaze", True, 22.0, 0.95, 15.0, metrics={"social_gaze_ratio": 0.78, "calibrated": True, "degree_verified": True}),
        "stimming": TaskResult("stimming", True, 45.0, 0.90, 15.0, metrics={"episode_count": 1, "stimming_ratio": 0.15, "dominant_body_part": "arm_flapping"}),
        "audio": TaskResult("audio", True, 30.0, 0.88, 15.0, metrics={"cue_count": 3, "miss_rate": 0.0, "latency_risk": 25.0, "prosody_risk": 20.0}),
        "balance": TaskResult("balance", True, 20.0, 0.92, 15.0, metrics={"step_off_count": 0, "sway_std_norm": 0.05}),
    }
    rep_a, json_a = finalize_and_save_session(
        tasks_a, cfg=cfg, child_id="EXCEL-A", age_years=4, session_name="sess_a", sessions_dir=tmp_path
    )
    assert json_a.is_file()
    assert (tmp_path / f"{rep_a.session_id}.pdf").is_file()
    excel_path = tmp_path / DEFAULT_EXCEL_FILENAME
    assert excel_path.is_file()

    # Second distinct session + upsert re-save of session A (must NOT duplicate session A)
    finalize_and_save_session(
        tasks_a, cfg=cfg, child_id="EXCEL-B", age_years=5, session_name="sess_b", sessions_dir=tmp_path
    )
    upsert_session_to_excel(rep_a, excel_path)

    wb = load_workbook(excel_path)
    assert wb.sheetnames == ["Sessions_Summary", "Station_Telemetry", "Citations_Methodology"]
    ws_sum = wb["Sessions_Summary"]
    assert ws_sum.max_row == 3  # 1 header + 2 unique sessions (no duplicate)
    ws_tel = wb["Station_Telemetry"]
    assert ws_tel.max_row == 9  # 1 header + 2 sessions x 4 stations
    ws_cit = wb["Citations_Methodology"]
    assert ws_cit.max_row == 6  # 1 header + 5 domains

    xlsx_bytes = render_session_excel_bytes(rep_a, existing_excel_path=excel_path)
    assert xlsx_bytes.startswith(b"PK") and len(xlsx_bytes) > 5000


def test_animated_speedometer_and_live_risk_estimator() -> None:
    import importlib.util
    from collections import deque

    if importlib.util.find_spec("streamlit") and importlib.util.find_spec("pandas"):
        from senseguard.dashboard.app import _estimate_live_station_risk
    else:
        from senseguard.web.engine import _estimate_live_risk as _estimate_live_station_risk
    from senseguard.reporting.speedometer import (
        render_animated_speedometer_html,
        score_to_angle_deg,
    )

    assert score_to_angle_deg(None) == -90.0
    assert score_to_angle_deg(0.0) == -90.0
    assert score_to_angle_deg(50.0) == 0.0
    assert score_to_angle_deg(100.0) == 90.0
    assert score_to_angle_deg(140.0) == 90.0

    html_out = render_animated_speedometer_html(
        72.5,
        "High Risk",
        prev_score=15.0,
        title="Overall Risk",
        mode_badge="FINAL RESULT",
        spring_easing=True,
    )
    assert "<svg" in html_out and "72.5%" in html_out and "High Risk" in html_out
    assert "prefers-reduced-motion: no-preference" in html_out
    assert "@keyframes sgSweep_" in html_out
    assert "rotate(-63.00deg)" in html_out  # from 15.0%
    assert "rotate(40.50deg)" in html_out  # to 72.5%

    # Live risk estimators react cleanly to gaze attention and body motion
    gaze_on = deque([1] * 20, maxlen=45)
    gaze_off = deque([0] * 20, maxlen=45)
    assert _estimate_live_station_risk("gaze", gaze_on, deque(maxlen=30)) == 0.0
    assert _estimate_live_station_risk("gaze", gaze_off, deque(maxlen=30)) == 100.0

    calm_poses = deque(
        [
            PoseFrame(
                i * 0.1,
                {
                    "left_shoulder": (0.40, 0.35),
                    "right_shoulder": (0.60, 0.35),
                    "left_hip": (0.42, 0.60),
                    "right_hip": (0.58, 0.60),
                    "left_wrist": (0.35, 0.55),
                    "right_wrist": (0.65, 0.55),
                    "nose": (0.50, 0.22),
                },
            )
            for i in range(15)
        ],
        maxlen=30,
    )
    active_poses = deque(
        [
            PoseFrame(
                i * 0.1,
                {
                    "left_shoulder": (0.40, 0.35),
                    "right_shoulder": (0.60, 0.35),
                    "left_hip": (0.42 + (0.04 if i % 2 else -0.04), 0.60),
                    "right_hip": (0.58 + (0.04 if i % 2 else -0.04), 0.60),
                    "left_wrist": (0.35, 0.45 + (0.05 if i % 2 else -0.05)),
                    "right_wrist": (0.65, 0.45 + (0.05 if i % 2 else -0.05)),
                    "nose": (0.50, 0.22),
                },
            )
            for i in range(15)
        ],
        maxlen=30,
    )
    calm_stim = _estimate_live_station_risk("stimming", deque(maxlen=45), calm_poses)
    active_stim = _estimate_live_station_risk("stimming", deque(maxlen=45), active_poses)
    assert calm_stim is not None and active_stim is not None and active_stim > calm_stim + 40.0

    calm_bal = _estimate_live_station_risk("balance", deque(maxlen=45), calm_poses)
    active_bal = _estimate_live_station_risk("balance", deque(maxlen=45), active_poses)
    assert calm_bal is not None and active_bal is not None and active_bal > calm_bal + 25.0
