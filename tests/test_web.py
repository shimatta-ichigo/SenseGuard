"""Unit and ASGI integration tests for the SenseGuard Starlette web application."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from senseguard.modules.gaze import GazeFrameObservation
from senseguard.schemas import TaskResult
from senseguard.web.engine import AutoCalibrator, SenseGuardWebEngine
from senseguard.web.server import create_app


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers: list[tuple[bytes, bytes]] = []
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    done_event = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
            for k, v in msg.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                done_event.set()

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def test_auto_calibrator_strict_3angle_lock_and_opposite_sign_rejection() -> None:
    cal = AutoCalibrator(target_yaw_deg=15.0, hold_required_s=0.8, auto_skip_timeout_s=None)
    assert cal.stage == "center"

    # Hold center (0 deg) across 1.0 s -> auto-locks and moves to left
    for i in range(6):
        t = 10.0 + i * 0.2
        cal.update(GazeFrameObservation(t, 0.50, 0.50, 1.0, 0.0), t)
    assert cal.stage == "left" and cal.lock_event_seq == 1

    # Small turn (-4 deg) must NOT lock
    for i in range(6):
        t = 12.0 + i * 0.2
        cal.update(GazeFrameObservation(t, 0.45, 0.50, -3.5, 0.0), t)
    assert cal.stage == "left"

    # Real left turn (-16 deg) for 1.0 s -> auto-locks left and advances to right
    for i in range(6):
        t = 14.0 + i * 0.2
        cal.update(GazeFrameObservation(t, 0.35, 0.50, -16.0, 0.0), t)
    assert cal.stage == "right" and cal.lock_event_seq == 2

    # Same-side turn (-15 deg again) must be rejected with opposite-side hint
    snap_same = cal.update(GazeFrameObservation(16.0, 0.36, 0.50, -15.5, 0.0), 16.0)
    assert snap_same["aligned"] is False
    assert "opposite" in snap_same["detail"].lower()

    # Opposite right turn (+17 deg) for 1.0 s -> completes with degree_verified=True
    for i in range(6):
        t = 17.0 + i * 0.2
        cal.update(GazeFrameObservation(t, 0.65, 0.50, 17.0, 0.0), t)
    assert cal.completed is True
    assert cal.skipped is False
    assert cal.profile is not None and cal.profile.degree_verified is True
    assert cal.lock_event_seq == 3


def test_auto_calibrator_toddler_timeout_and_manual_skip() -> None:
    cal_t = AutoCalibrator(target_yaw_deg=15.0, hold_required_s=0.8, auto_skip_timeout_s=10.0)
    cal_t.update(None, 100.0)
    assert cal_t.completed is False
    snap = cal_t.update(None, 110.5)
    assert snap["completed"] is True and snap["skipped"] is True and snap["degree_verified"] is False

    cal_m = AutoCalibrator(target_yaw_deg=15.0, hold_required_s=0.8, auto_skip_timeout_s=None)
    prof = cal_m.skip()
    assert cal_m.completed is True and prof.degree_verified is False


def test_web_engine_smart_autoflow_and_starlette_routes() -> None:
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    # 1. Start Smart Auto-Flow -> enters hands-free calibrating phase
    st = eng.start_smart_screening()
    assert st["phase"] == "calibrating" and st["smart_flow_active"] is True

    # 2. Skip calibration -> enters recording gaze
    st = eng.skip_calibration()
    assert st["phase"] == "recording" and st["active_step"] == "gaze"

    # 3. Completing gaze under Smart Auto-Flow queues 3s transition to stimming
    res_g = TaskResult("gaze", True, 20.0, 0.94, 15.0, metrics={"social_gaze_ratio": 0.80, "calibrated": True, "degree_verified": True})
    with eng._lock:
        eng._finish_station_locked("gaze", res_g)
    st = eng.get_state()
    assert st["phase"] == "transition" and eng.transition_target == "stimming"

    # 4. Completing stimming pauses cleanly for Station 2 Audio handoff
    res_s = TaskResult("stimming", True, 15.0, 0.90, 15.0, metrics={"episode_count": 0, "stimming_ratio": 0.0, "dominant_body_part": "none"})
    with eng._lock:
        eng._finish_station_locked("stimming", res_s)
    st = eng.get_state()
    assert st["phase"] == "await_continue" and st["pending_next_station"] == "audio"

    # 5. Completing audio pauses cleanly for Station 3 Balance Beam handoff
    res_a = TaskResult("audio", True, 35.0, 0.88, 15.0, metrics={"cue_count": 3, "miss_rate": 0.0, "latency_risk": 35.0, "prosody_risk": 20.0})
    with eng._lock:
        eng._finish_station_locked("audio", res_a)
    st = eng.get_state()
    assert st["phase"] == "await_continue" and st["pending_next_station"] == "balance"

    # 6. Completing balance transitions directly to Summary report
    res_b = TaskResult("balance", True, 18.0, 0.92, 15.0, metrics={"step_off_count": 0, "sway_std_norm": 0.04})
    with eng._lock:
        eng._finish_station_locked("balance", res_b)
    st = eng.get_state()
    assert st["active_step"] == "report" and st["completed_count"] == 4
    assert st["report"] is not None and st["report"]["overall_risk_score"] is not None

    # 7. ASGI route verification (HTML, REST state, settings, examiner proof, PDF, Excel, JSON)
    async def _run_routes() -> None:
        code, _, body = await _asgi_request(app, "GET", "/")
        assert code == 200 and b"SenseGuard" in body

        code, _, body = await _asgi_request(app, "GET", "/api/state")
        assert code == 200 and json.loads(body)["completed_count"] == 4

        code, _, body = await _asgi_request(
            app, "POST", "/api/settings", json_body={"child_id": "DEMO-WEB", "age_years": 5, "target_calib_deg": 20}
        )
        assert code == 200
        updated = json.loads(body)
        assert updated["child_id"] == "DEMO-WEB" and updated["age_years"] == 5

        code, _, body = await _asgi_request(app, "GET", "/api/examiner")
        assert code == 200
        ex = json.loads(body)
        assert len(ex["pipeline_rows"]) == 4 and "fusion" in ex["citations"]

        code, _, body = await _asgi_request(app, "GET", "/api/hardware")
        assert code == 200 and "microphones" in json.loads(body)

        code, hdrs, body = await _asgi_request(app, "GET", "/api/export/pdf")
        assert code == 200 and body.startswith(b"%PDF-") and "pdf" in hdrs.get("content-type", "")

        code, _, body = await _asgi_request(app, "GET", "/api/export/excel")
        assert code == 200 and body.startswith(b"PK")

        code, _, body = await _asgi_request(app, "GET", "/api/export/json")
        assert code == 200 and json.loads(body)["child_id"] == "DEMO-WEB"

        code, _, body = await _asgi_request(app, "GET", "/api/export/print-data")
        assert code == 200 and json.loads(body)["gauge_data_uri"].startswith("data:image/png;base64,")

    asyncio.run(_run_routes())


def test_unavailable_secondary_camera_cached_without_reprobe(monkeypatch: Any) -> None:
    from senseguard.web import engine as web_engine

    probe_calls: list[int] = []

    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            return None

    def _fake_open(idx: int) -> _ClosedCap:
        probe_calls.append(idx)
        return _ClosedCap()

    monkeypatch.setattr(web_engine, "open_camera_capture", _fake_open)
    eng = SenseGuardWebEngine(enable_camera_loop=False)

    # First resolution probes Camera 1 once, caches unavailable, and falls back to 0
    assert eng._resolve_camera_index(1, 0) == 0
    assert probe_calls == [1]
    assert 1 in eng._unavailable_cams

    # Subsequent calls MUST NOT re-probe Camera 1 (zero reopen stall on Balance tab)
    for _ in range(10):
        assert eng._resolve_camera_index(1, 0) == 0
    assert probe_calls == [1]

    # Separate monotonic timestamps per warm detector
    t_g1 = eng._detectors.next_ts("gaze")
    t_g2 = eng._detectors.next_ts("gaze")
    t_p1 = eng._detectors.next_ts("pose")
    assert t_g2 > t_g1 and t_p1 >= 1


def test_stage0_face_position_gate_and_gaze_live_telemetry() -> None:
    from senseguard.schemas import CalibrationProfile
    from senseguard.web.engine import compute_gaze_live_telemetry, evaluate_face_position

    # Position validation checks distance & centering accurately
    ok_far, msg_far = evaluate_face_position({"cx": 0.50, "cy": 0.48, "w": 0.10, "h": 0.14}, 0.0)
    assert ok_far is False and "closer" in msg_far.lower()

    ok_close, msg_close = evaluate_face_position({"cx": 0.50, "cy": 0.48, "w": 0.62, "h": 0.75}, 0.0)
    assert ok_close is False and "back" in msg_close.lower()

    ok_side, msg_side = evaluate_face_position({"cx": 0.18, "cy": 0.48, "w": 0.28, "h": 0.36}, 0.0)
    assert ok_side is False and "center" in msg_side.lower()

    good_box = {"cx": 0.50, "cy": 0.48, "w": 0.28, "h": 0.36}
    ok_good, _ = evaluate_face_position(good_box, 1.5)
    assert ok_good is True

    # Stage 0 gate blocks calibration until face is centered & steady for 0.6 s
    cal = AutoCalibrator(target_yaw_deg=15.0, hold_required_s=0.8, position_hold_s=0.6, require_position_gate=True)
    assert cal.stage == "position" and cal.position_verified is False

    # Off-center face stays stuck at Stage 0
    for i in range(5):
        cal.update(GazeFrameObservation(i * 0.2, 0.5, 0.5, 0.0, 0.0), i * 0.2, face_box={"cx": 0.15, "cy": 0.5, "w": 0.28, "h": 0.36})
    assert cal.stage == "position" and cal.position_verified is False

    # Properly centered face for 0.8 s locks Stage 0 and advances straight into Step 1 (center)
    for i in range(5):
        t = 5.0 + i * 0.2
        cal.update(GazeFrameObservation(t, 0.5, 0.5, 1.0, 0.0), t, face_box=good_box)
    assert cal.position_verified is True and cal.stage == "center" and cal.lock_event_seq == 1

    # Gaze live telemetry reports exact on-screen vs off-screen direction and 2D reticle coordinates
    prof = CalibrationProfile(center_iris_x=0.5, center_iris_y=0.5, left_iris_x=0.35, right_iris_x=0.65)
    gl_on = compute_gaze_live_telemetry(GazeFrameObservation(1.0, 0.50, 0.50, 1.0, 0.0), True, prof, good_box, 92.0)
    assert gl_on["status"] == "on_screen" and gl_on["direction"] == "On-Screen Gaze"
    assert 0.0 <= gl_on["gaze_x"] <= 1.0 and 0.0 <= gl_on["gaze_y"] <= 1.0

    gl_left = compute_gaze_live_telemetry(GazeFrameObservation(2.0, 0.24, 0.50, -28.0, 0.0), False, prof, good_box, 40.0)
    assert gl_left["status"] == "looking_away" and gl_left["direction"] == "Looking Left"
    assert gl_left["gaze_x"] < 0.0

    gl_none = compute_gaze_live_telemetry(None, False, prof, None, 0.0)
    assert gl_none["status"] == "no_face" and gl_none["face_in_frame"] is False


def test_ws_video_streams_binary_jpeg_and_exits_cleanly() -> None:
    import numpy as np

    eng = SenseGuardWebEngine(enable_camera_loop=False)
    eng._publish_jpeg(np.full((120, 160, 3), 120, dtype=np.uint8), force=True)
    app = create_app(engine=eng)

    async def _run_ws() -> bytes:
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/ws/video",
            "raw_path": b"/ws/video",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50001),
            "server": ("127.0.0.1", 8000),
            "subprotocols": [],
        }
        got_bytes: list[bytes] = []
        sent_connect = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_connect
            if not sent_connect:
                sent_connect = True
                return {"type": "websocket.connect"}
            await asyncio.sleep(0.05)
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(msg: dict[str, Any]) -> None:
            if msg["type"] == "websocket.send" and msg.get("bytes"):
                got_bytes.append(msg["bytes"])
                raise RuntimeError("stop-after-first-frame")

        await app(scope, receive, send)
        return got_bytes[0] if got_bytes else b""

    frame_bytes = asyncio.run(_run_ws())
    assert frame_bytes.startswith(b"\xff\xd8") and len(frame_bytes) > 500


def test_pose_framing_readiness_and_directional_face_hints() -> None:
    from senseguard.web.engine import evaluate_face_position, evaluate_pose_framing

    # Directional face hints align with selfie-mirrored display
    ok_l, msg_l = evaluate_face_position({"cx": 0.18, "cy": 0.48, "w": 0.26, "h": 0.34}, 0.0)
    assert ok_l is False and "right" in msg_l.lower() and "center" in msg_l.lower()

    ok_r, msg_r = evaluate_face_position({"cx": 0.82, "cy": 0.48, "w": 0.26, "h": 0.34}, 0.0)
    assert ok_r is False and "left" in msg_r.lower() and "center" in msg_r.lower()

    # Station 1B (Stimming): requires shoulders + wrists visible in frame
    p_none = evaluate_pose_framing("stimming", None)
    assert p_none["status"] == "missing" and p_none["ready"] is False

    p_no_wrists = evaluate_pose_framing(
        "stimming",
        {"left_shoulder": (0.4, 0.4), "right_shoulder": (0.6, 0.4)},
    )
    assert p_no_wrists["status"] == "adjust" and "wrists" in p_no_wrists["title"].lower()

    p_stim_ok = evaluate_pose_framing(
        "stimming",
        {
            "left_shoulder": (0.4, 0.4),
            "right_shoulder": (0.6, 0.4),
            "left_wrist": (0.35, 0.72),
            "right_wrist": (0.65, 0.72),
        },
    )
    assert p_stim_ok["status"] == "ready" and p_stim_ok["ready"] is True

    # Station 3 (Balance): requires shoulders + hips + ankles visible in frame
    p_no_feet = evaluate_pose_framing(
        "balance",
        {
            "left_shoulder": (0.42, 0.22),
            "right_shoulder": (0.58, 0.22),
            "left_hip": (0.44, 0.52),
            "right_hip": (0.56, 0.52),
        },
    )
    assert p_no_feet["status"] == "adjust" and "feet" in p_no_feet["title"].lower()

    p_bal_ok = evaluate_pose_framing(
        "balance",
        {
            "left_shoulder": (0.42, 0.20),
            "right_shoulder": (0.58, 0.20),
            "left_hip": (0.44, 0.50),
            "right_hip": (0.56, 0.50),
            "left_ankle": (0.45, 0.88),
            "right_ankle": (0.55, 0.88),
        },
    )
    assert p_bal_ok["status"] == "ready" and p_bal_ok["ready"] is True

    # Web engine state snapshot exposes pose_live, frame_size & face_detected
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    st = eng.get_state()
    assert "pose_live" in st and "frame_size" in st and len(st["frame_size"]) == 2
    assert "face_detected" in st["gaze_live"]


def test_raspberry_pi_arm_profile_and_unix_lf_shell_scripts() -> None:
    from senseguard.config import load_config, project_root
    from senseguard.web.engine import (
        _inference_max_width,
        _is_raspberry_pi_arm,
        _jpeg_stream_profile,
        _preferred_web_resolution,
    )

    cfg = load_config()
    assert _is_raspberry_pi_arm("aarch64") is True
    assert _is_raspberry_pi_arm("armv7l") is True
    assert _is_raspberry_pi_arm("AMD64") is False

    assert _preferred_web_resolution(cfg, machine="aarch64") == (1280, 720)
    assert _preferred_web_resolution(cfg, machine="AMD64") == (1280, 720)
    assert _jpeg_stream_profile(machine="aarch64") == (0.030, 960, 75)
    assert _jpeg_stream_profile(machine="AMD64") == (0.045, 960, 75)
    assert _inference_max_width("gaze", machine="aarch64") == 384
    assert _inference_max_width("stimming", machine="aarch64") == 256
    assert _inference_max_width("balance", machine="aarch64") == 256
    assert _inference_max_width("stimming", machine="AMD64") == 640

    eng = SenseGuardWebEngine(enable_camera_loop=False)
    assert isinstance(eng.get_state().get("lite_ui"), bool)

    scripts_dir = project_root() / "scripts"
    sh_files = sorted(scripts_dir.glob("*.sh"))
    assert len(sh_files) >= 3
    for sh in sh_files:
        raw = sh.read_bytes()
        assert b"\r" not in raw, f"Windows CRLF detected in {sh.name}; must be Unix LF for Raspberry Pi Bash."


def test_async_video_recorder_and_api_videos(tmp_path: Any, monkeypatch: Any) -> None:
    import time
    import cv2
    import numpy as np
    from senseguard.capture.recorder import AsyncVideoRecorder

    monkeypatch.setenv("SENSEGUARD_RECORDINGS_DIR", str(tmp_path))

    rec = AsyncVideoRecorder(tmp_path, child_id="CHILD 01/test", station="gaze", target_fps=15.0)
    rec.start()
    frame = np.full((240, 320, 3), (40, 120, 200), dtype=np.uint8)
    for _ in range(8):
        rec.write_frame(frame)
        time.sleep(0.04)
    saved = rec.stop()
    assert saved is not None and saved.is_file() and saved.stat().st_size > 1000
    assert saved.parent == tmp_path / "1A_Eye_Gaze"
    assert "CHILD_01_test_gaze" in saved.name

    # Verify video opens and decodes back cleanly via OpenCV
    cap = cv2.VideoCapture(str(saved))
    ok, decoded = cap.read()
    cap.release()
    assert ok is True and decoded is not None and decoded.shape[:2] == (240, 320)

    # Empty recording leaves no zero-byte stub behind
    empty_rec = AsyncVideoRecorder(tmp_path, child_id="EMPTY", station="balance")
    empty_rec.start()
    assert empty_rec.stop() is None

    # Verify ASGI /api/videos listing, download, and path-traversal rejection
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    st_list, _, body_list = asyncio.run(_asgi_request(app, "GET", "/api/videos"))
    assert st_list == 200
    payload = json.loads(body_list.decode("utf-8"))
    assert payload["recordings_dir"] == str(tmp_path)
    assert any(v["filename"] == saved.name for v in payload["videos"])

    st_dl, _, body_dl = asyncio.run(_asgi_request(app, "GET", f"/api/videos/{saved.name}"))
    assert st_dl == 200 and len(body_dl) == saved.stat().st_size

    st_bad, _, _ = asyncio.run(_asgi_request(app, "GET", "/api/videos/nonexistent.mp4"))
    assert st_bad == 404

    st_set, _, body_set = asyncio.run(_asgi_request(app, "POST", "/api/settings", json_body={"record_videos": False}))
    assert st_set == 200 and json.loads(body_set.decode("utf-8"))["settings"]["record_videos"] is False


def test_v4l2_camera_discovery_filters_metadata_and_numbers_duplicates(tmp_path: Any, monkeypatch: Any) -> None:
    from pathlib import Path
    from senseguard.web.engine import discover_video_cameras

    by_id = tmp_path / "by-id"
    by_id.mkdir()
    mapping = {
        "usb-XZD_CAMTECH_RINGO_202001010001-video-index0": tmp_path / "video0",
        "usb-XZD_CAMTECH_RINGO_202001010001-video-index1": tmp_path / "video1",
        "usb-HD_video_202001010002-video-index0": tmp_path / "video2",
        "usb-HD_video_202001010002-video-index1": tmp_path / "video3",
        "usb-HD_video_202001010003-video-index0": tmp_path / "video4",
        "usb-HD_video_202001010003-video-index1": tmp_path / "video5",
    }
    for name in mapping:
        (by_id / name).write_text("", encoding="utf-8")

    orig_resolve = Path.resolve

    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.parent == by_id and self.name in mapping:
            return mapping[self.name]
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _fake_resolve)

    cams = discover_video_cameras(by_id)
    assert [c["index"] for c in cams] == [0, 2, 4]
    assert [c["name"] for c in cams] == ["XZD CAMTECH RINGO", "HD video #1", "HD video #2"]
    assert all("/dev/video" in c["label"] for c in cams)


def test_dual_balance_composite_fusion_and_settings_api(monkeypatch: Any) -> None:
    import numpy as np
    from senseguard.config import load_config
    from senseguard.web import engine as web_engine
    from senseguard.web.engine import compose_dual_balance_frame, fuse_dual_balance_results

    cfg = load_config()
    assert cfg.hardware.balance_camera_index == 2
    assert cfg.hardware.balance_camera_2_index == 4

    # 1. Side-by-side dual Balance frame composition preserves aspect ratio at HD 800px/pane
    import cv2

    f1 = np.full((720, 1280, 3), 50, dtype=np.uint8)
    f2 = np.full((720, 1280, 3), 90, dtype=np.uint8)
    comp = compose_dual_balance_frame(f1, f2, label1="BEAM CAM 1 (0)", label2="BEAM CAM 2 (2)")
    assert comp.shape == (450, 1602, 3)

    f1_43 = np.full((480, 640, 3), 50, dtype=np.uint8)
    f2_43 = np.full((480, 640, 3), 90, dtype=np.uint8)
    comp_43 = compose_dual_balance_frame(f1_43, f2_43)
    assert comp_43.shape == (600, 1602, 3)

    # Dual-view JPEG publisher keeps full 1602px width instead of downscaling to 960px
    eng_jpg = SenseGuardWebEngine(enable_camera_loop=False)
    eng_jpg._publish_jpeg(comp, force=True, dual_view=True)
    got_jpg = eng_jpg.get_latest_jpeg(-1, timeout_s=0.2)
    assert got_jpg is not None
    dec = cv2.imdecode(np.frombuffer(got_jpg[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None and dec.shape == (450, 1602, 3)

    # 2. Dual-view balance fusion: average when stable, max() when step-off detected on either angle
    r1 = TaskResult(
        "balance",
        True,
        20.0,
        0.90,
        15.0,
        metrics={"step_off_count": 0, "sway_std_norm": 0.04, "mean_shoulder_tilt_deg": 4.2, "detection_ratio": 0.92},
    )
    r2 = TaskResult(
        "balance",
        True,
        40.0,
        0.86,
        15.0,
        metrics={"step_off_count": 0, "sway_std_norm": 0.06, "mean_shoulder_tilt_deg": 5.8, "detection_ratio": 0.88},
    )
    fused_avg = fuse_dual_balance_results(r1, r2)
    assert fused_avg.completed is True and fused_avg.risk_score == 30.0
    assert fused_avg.metrics["dual_camera_active"] is True
    assert fused_avg.metrics["cam1_risk_score"] == 20.0
    assert fused_avg.metrics["cam2_risk_score"] == 40.0
    assert fused_avg.metrics["sway_std_norm"] == 0.06
    assert fused_avg.metrics["mean_shoulder_tilt_deg"] == 5.8

    r2_stepoff = TaskResult(
        "balance",
        True,
        74.0,
        0.88,
        15.0,
        metrics={"step_off_count": 2, "sway_std_norm": 0.14, "mean_shoulder_tilt_deg": 12.5, "detection_ratio": 0.90},
    )
    fused_step = fuse_dual_balance_results(r1, r2_stepoff)
    assert fused_step.risk_score == 74.0
    assert fused_step.metrics["step_off_count"] == 2

    # Seamless single-camera fallback if Cam 2 failed to score
    r2_bad = TaskResult("balance", False, None, 0.0, 15.0, error_reason="No pose detected")
    fused_fb = fuse_dual_balance_results(r1, r2_bad)
    assert fused_fb.risk_score == 20.0 and fused_fb.metrics.get("dual_camera_active") is not True

    # 3. Settings API & hardware listing for 3rd camera
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    assert eng._resolve_optional_camera_index(2, exclude_idx=2) is None
    probe_calls: list[int] = []

    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            return None

    monkeypatch.setattr(web_engine, "open_camera_capture", lambda idx: (probe_calls.append(idx), _ClosedCap())[1])
    assert eng._resolve_optional_camera_index(4, exclude_idx=2) is None
    assert eng._resolve_optional_camera_index(4, exclude_idx=2) is None
    assert probe_calls == [4]

    async def _run_api() -> None:
        code, _, body = await _asgi_request(app, "POST", "/api/settings", json_body={"balance_cam2_index": "4"})
        assert code == 200 and json.loads(body)["settings"]["balance_cam2_index"] == 4

        code, _, body = await _asgi_request(app, "POST", "/api/settings", json_body={"balance_cam2_index": "off"})
        assert code == 200 and json.loads(body)["settings"]["balance_cam2_index"] == "off"
        assert eng._effective_cfg().hardware.balance_camera_2_index is None

        code, _, body = await _asgi_request(app, "POST", "/api/settings", json_body={"balance_cam2_index": "auto"})
        assert code == 200 and json.loads(body)["settings"]["balance_cam2_index"] is None
        assert eng._effective_cfg().hardware.balance_camera_2_index == 4

        code, _, body = await _asgi_request(app, "GET", "/api/hardware")
        assert code == 200
        hw = json.loads(body)
        assert "cameras" in hw and "dual_balance_active" in hw and "balance_cam2_index" in hw["selected"]

    asyncio.run(_run_api())


def test_audio_native_sample_rate_fallback_and_resampling(monkeypatch: Any) -> None:
    import numpy as np
    import sounddevice as sd
    from senseguard.capture import audio_io
    from senseguard.web import engine as web_engine

    attempted: list[tuple[int, int]] = []

    class _FakeStream:
        def __init__(self, *, samplerate: int, channels: int, callback: Any, **_kwargs: Any) -> None:
            attempted.append((int(samplerate), int(channels)))
            if int(samplerate) == 16000 or int(channels) == 1:
                raise sd.PortAudioError("ALSA device requires native 48000 Hz stereo")
            self._sr = int(samplerate)
            self._ch = int(channels)
            self._cb = callback

        def __enter__(self) -> _FakeStream:
            t = np.arange(int(0.4 * self._sr), dtype=np.float32) / float(self._sr)
            wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
            stereo = np.stack([wave, wave], axis=1).astype(np.float32)
            try:
                self._cb(stereo, len(stereo), None, None)
            except sd.CallbackStop:
                pass
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

    monkeypatch.setattr(audio_io.sd, "InputStream", _FakeStream)
    monkeypatch.setattr(
        audio_io.sd,
        "query_devices",
        lambda *_a, **_k: {"default_samplerate": 48000.0, "max_input_channels": 2},
    )
    monkeypatch.setattr(audio_io.sd, "stop", lambda: None)

    cap = audio_io.record_with_prompt(
        record_duration_s=0.4,
        pre_cue_silence_s=0.1,
        sample_rate=16000,
        channels=1,
        device_index=6,
    )
    assert attempted == [(16000, 1), (48000, 1), (48000, 2)]
    assert cap.sample_rate == 16000
    assert cap.samples.ndim == 1
    assert abs(len(cap.samples) - 6400) <= 128
    assert float(np.max(np.abs(cap.samples))) > 0.1

    # Also verify test_microphone falls back to native 48 kHz stereo cleanly
    rec_calls: list[tuple[int, int]] = []

    def _fake_rec(n_samples: int, *, samplerate: int, channels: int, **_kwargs: Any) -> np.ndarray:
        rec_calls.append((int(samplerate), int(channels)))
        if int(samplerate) == 16000 or int(channels) == 1:
            raise sd.PortAudioError("Unsupported rate/channels")
        return np.full((n_samples, channels), 0.05, dtype=np.float32)

    monkeypatch.setattr(web_engine.sd, "rec", _fake_rec)
    monkeypatch.setattr(
        web_engine.sd,
        "query_devices",
        lambda *_a, **_k: {"default_samplerate": 48000.0, "max_input_channels": 2},
    )
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    res = eng.test_microphone(duration_s=0.4)
    assert rec_calls == [(16000, 1), (48000, 1), (48000, 2)]
    assert res["ok"] is True and res["signal_detected"] is True and res["sample_rate"] == 48000


def test_v4l2_by_path_discovers_identical_serial_dual_cameras(tmp_path: Any, monkeypatch: Any) -> None:
    from pathlib import Path
    from senseguard.web.engine import discover_video_cameras

    by_id = tmp_path / "by-id"
    by_path = tmp_path / "by-path"
    sys_v4l = tmp_path / "sys_v4l"
    by_id.mkdir()
    by_path.mkdir()
    for idx, model in ((0, "CAMTECH RINGO: CAMTECH RINGO"), (2, "HD video: HD video"), (4, "HD video: HD video")):
        d = sys_v4l / f"video{idx}"
        d.mkdir(parents=True)
        (d / "name").write_text(model + "\n", encoding="utf-8")

    # Simulate Linux udev by-id collision where two identical HD video webcams overwrite to only video4
    id_map = {
        "usb-XZD_CAMTECH_RINGO_202001010001-video-index0": tmp_path / "video0",
        "usb-Generic_HD_video_202001010001-video-index0": tmp_path / "video4",
    }
    path_map = {
        "platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.1:1.0-video-index0": tmp_path / "video0",
        "platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.1:1.0-video-index1": tmp_path / "video1",
        "platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.2:1.0-video-index0": tmp_path / "video2",
        "platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.2:1.0-video-index1": tmp_path / "video3",
        "platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.3:1.0-video-index0": tmp_path / "video4",
        "platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.3:1.0-video-index1": tmp_path / "video5",
        "platform-fe800000.isp-video-index0": tmp_path / "video14",
    }
    class _FakeLink:
        def __init__(self, name: str, target: Path) -> None:
            self.name = name
            self._target = target

        def resolve(self) -> Path:
            return self._target

        def __lt__(self, other: _FakeLink) -> bool:
            return self.name < other.name

    class _FakeDir:
        def __init__(self, entries: dict[str, Path]) -> None:
            self._entries = [_FakeLink(k, v) for k, v in entries.items()]

        def is_dir(self) -> bool:
            return True

        def iterdir(self) -> list[_FakeLink]:
            return list(self._entries)

    cams = discover_video_cameras(
        _FakeDir(id_map),  # type: ignore[arg-type]
        v4l_by_path_dir=_FakeDir(path_map),  # type: ignore[arg-type]
        sys_v4l_dir=sys_v4l,
    )
    assert [c["index"] for c in cams] == [0, 2, 4]
    assert cams[0]["port"] == "USB 1.1"
    assert cams[1]["port"] == "USB 1.2" and "HD video" in cams[1]["name"]
    assert cams[2]["port"] == "USB 1.3" and "HD video" in cams[2]["name"]
    assert "USB 1.2" in cams[1]["label"] and "USB 1.3" in cams[2]["label"]


def test_live_mic_monitor_hardware_prefs_and_usb_mic_preference(tmp_path: Any, monkeypatch: Any) -> None:
    import numpy as np
    import sounddevice as sd
    from senseguard.web import engine as web_engine
    from senseguard.web.engine import pick_preferred_usb_mic

    prefs_file = tmp_path / "hardware_prefs.json"
    monkeypatch.setenv("SENSEGUARD_HARDWARE_PREFS", str(prefs_file))

    devices_boot1 = [
        {"name": "HDMI Out", "max_input_channels": 0, "default_samplerate": 48000.0},
        {"name": "CAMTECH RINGO: USB Audio (hw:3,0)", "max_input_channels": 2, "default_samplerate": 44100.0},
        {"name": "HD video: USB Audio (hw:4,0)", "max_input_channels": 1, "default_samplerate": 48000.0},
        {"name": "HD video: USB Audio (hw:5,0)", "max_input_channels": 1, "default_samplerate": 48000.0},
        {"name": "Razer Seiren Mini: USB Audio (hw:6,0)", "max_input_channels": 2, "default_samplerate": 48000.0},
    ]

    # 1. Auto-preference picks Razer Seiren Mini over webcam microphones
    mics_list = [{"index": i, "name": d["name"]} for i, d in enumerate(devices_boot1) if d["max_input_channels"] > 0]
    pref = pick_preferred_usb_mic(mics_list)
    assert pref is not None and pref["index"] == 4 and "Razer Seiren Mini" in pref["name"]

    current_devices = list(devices_boot1)

    def _fake_query(device: Any = None, kind: Any = None) -> Any:
        if device is None and kind is None:
            return current_devices
        if device is not None:
            return current_devices[int(device)]
        return current_devices[-1]

    started_streams: list[tuple[int, int, int | None]] = []
    closed_count = 0

    class _FakeMonitorStream:
        def __init__(self, *, samplerate: int, channels: int, device: Any, callback: Any, **_kw: Any) -> None:
            if int(samplerate) == 16000 or int(channels) == 1:
                raise sd.PortAudioError("ALSA requires native 48000 Hz stereo")
            self._sr = int(samplerate)
            self._ch = int(channels)
            self._dev = device
            self._cb = callback

        def start(self) -> None:
            started_streams.append((self._sr, self._ch, self._dev))
            buf = np.full((1024, self._ch), 0.12, dtype=np.float32)
            self._cb(buf, len(buf), None, None)

        def stop(self) -> None:
            return None

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    monkeypatch.setattr(web_engine.sd, "query_devices", _fake_query)
    monkeypatch.setattr(web_engine.sd, "InputStream", _FakeMonitorStream)
    monkeypatch.setattr(web_engine.sd, "_terminate", lambda: None, raising=False)
    monkeypatch.setattr(web_engine.sd, "_initialize", lambda: None, raising=False)

    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    # 2. Live continuous mic monitor starts with native 48 kHz stereo fallback and updates VU/dB state
    async def _run_monitor_api() -> None:
        code, _, body = await _asgi_request(
            app, "POST", "/api/hardware/mic-monitor/start", json_body={"audio_device_index": "4"}
        )
        assert code == 200
        snap = json.loads(body)
        assert snap["active"] is True and snap["sample_rate"] == 48000 and snap["level_pct"] > 50.0
        assert "Razer Seiren Mini" in snap["device_name"]

        code, _, body = await _asgi_request(app, "GET", "/api/state")
        assert code == 200 and json.loads(body)["mic_monitor"]["active"] is True

        code, _, body = await _asgi_request(app, "POST", "/api/hardware/mic-monitor/stop")
        assert code == 200 and json.loads(body)["active"] is False

        # Save cameras + mic to hardware_prefs.json
        code, _, _ = await _asgi_request(
            app,
            "POST",
            "/api/settings",
            json_body={"gaze_cam_index": "0", "balance_cam_index": "2", "balance_cam2_index": "4", "audio_device_index": "4"},
        )
        assert code == 200

    asyncio.run(_run_monitor_api())
    assert started_streams == [(48000, 2, 4)] and closed_count >= 1
    assert prefs_file.is_file()

    # 3. Simulate Pi reboot where Razer Seiren Mini shifts from index 4 to index 1 -> resolved by saved name!
    current_devices = [
        {"name": "CAMTECH RINGO: USB Audio (hw:3,0)", "max_input_channels": 2, "default_samplerate": 44100.0},
        {"name": "Razer Seiren Mini: USB Audio (hw:4,0)", "max_input_channels": 2, "default_samplerate": 48000.0},
    ]
    eng2 = SenseGuardWebEngine(enable_camera_loop=False)
    resolved_idx, resolved_name = eng2._resolve_audio_device()
    assert resolved_idx == 1 and "Razer Seiren Mini" in resolved_name
    assert eng2.balance_cam_override == 2 and eng2.balance_cam2_override == 4


def test_wav_recording_listing_download_and_dual_balance_pdf(tmp_path: Any, monkeypatch: Any) -> None:
    import soundfile as sf
    import numpy as np
    from senseguard.capture.recorder import make_recording_output_path
    from senseguard.fusion.scoring import fuse_session
    from senseguard.reporting.pdf_export import _plain_station_summary, _technical_metric_lines, render_session_pdf_bytes

    monkeypatch.setenv("SENSEGUARD_RECORDINGS_DIR", str(tmp_path))
    wav_path = make_recording_output_path(tmp_path, child_id="CHILD-9", station="audio", ext=".wav")
    sf.write(str(wav_path), np.zeros(1600, dtype=np.float32), 16000)

    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    st_list, _, body_list = asyncio.run(_asgi_request(app, "GET", "/api/videos"))
    assert st_list == 200
    items = json.loads(body_list.decode("utf-8"))["videos"]
    wav_row = next((it for it in items if it["filename"] == wav_path.name), None)
    assert wav_row is not None and wav_row["kind"] == "audio"

    st_dl, hdrs, body_dl = asyncio.run(_asgi_request(app, "GET", f"/api/videos/{wav_path.name}"))
    assert st_dl == 200 and "audio/wav" in hdrs.get("content-type", "") and len(body_dl) == wav_path.stat().st_size

    # Verify dual-camera Balance fusion breakdown appears in PDF summary & technical lines
    bal_dual = TaskResult(
        "balance",
        True,
        34.0,
        0.92,
        15.0,
        metrics={
            "step_off_count": 0,
            "sway_std_norm": 0.06,
            "mean_shoulder_tilt_deg": 5.1,
            "dual_camera_active": True,
            "cam1_risk_score": 28.0,
            "cam2_risk_score": 40.0,
        },
    )
    summary_txt = _plain_station_summary("balance", bal_dual, 33.0, 66.0)
    assert "Dual-view fusion" in summary_txt and "28.0%" in summary_txt and "40.0%" in summary_txt
    tech_lines = _technical_metric_lines("balance", bal_dual)
    assert any("Dual-angle Balance fusion" in ln and "34.0%" in ln for ln in tech_lines)

    rep = fuse_session({"balance": bal_dual}, eng.cfg.fusion, child_id="DUAL-TEST", age_years=4)
    pdf_bytes = render_session_pdf_bytes(rep)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 5000


def test_dual_balance_stop_button_pi_profile_and_side_walk_live_risk() -> None:
    from collections import deque
    import numpy as np
    from senseguard.modules.pose_utils import PoseFrame
    from senseguard.web.engine import (
        _dual_balance_profile,
        _estimate_live_risk,
        compose_dual_balance_frame,
    )

    # 1. Thermal-safe Pi ARM64 vs desktop dual-Balance profiles
    assert _dual_balance_profile(machine="aarch64") == (640, 480, 15, 640, 0.075, 78)
    assert _dual_balance_profile(machine="AMD64") == (1280, 720, 30, 800, 0.045, 82)
    f_pi = np.full((480, 640, 3), 80, dtype=np.uint8)
    assert compose_dual_balance_frame(f_pi, f_pi, pane_width=640).shape == (480, 1282, 3)

    # 2. Side-angle smooth walk across beam MUST read Low Risk (not falsely spike to 100%)
    walk_win: deque[PoseFrame] = deque(maxlen=30)
    for i in range(20):
        cx = 0.20 + i * 0.03  # steady walking pan across side-view frame
        pts = {
            "left_shoulder": (cx - 0.01, 0.25),
            "right_shoulder": (cx + 0.01, 0.25),  # overlapping shoulders in side profile
            "left_hip": (cx - 0.01, 0.55),
            "right_hip": (cx + 0.01, 0.55),
            "left_ankle": (cx - 0.02, 0.88),
            "right_ankle": (cx + 0.02, 0.88),
        }
        walk_win.append(PoseFrame(timestamp_s=i * 0.1, points=pts, aspect_ratio=4 / 3))
    steady_risk = _estimate_live_risk("balance", deque(), walk_win)
    assert steady_risk is not None and steady_risk < 20.0

    # Heavy oscillating sway MUST still score High Risk
    wobble_win: deque[PoseFrame] = deque(maxlen=30)
    for i in range(20):
        off = 0.09 if (i % 2 == 0) else -0.09
        pts = {
            "left_shoulder": (0.42 + off * 1.4, 0.24),
            "right_shoulder": (0.58 + off * 1.4, 0.29),
            "left_hip": (0.44 + off, 0.55),
            "right_hip": (0.56 + off, 0.55),
        }
        wobble_win.append(PoseFrame(timestamp_s=i * 0.1, points=pts, aspect_ratio=4 / 3))
    wobble_risk = _estimate_live_risk("balance", deque(), wobble_win)
    assert wobble_risk is not None and wobble_risk > 65.0

    # 3. Regression: Stop & Score during dual-camera Balance finalizes cleanly without .samples or step errors
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    eng.record_videos = False
    app = create_app(engine=eng)
    eng.start_station("balance")
    assert eng.phase == "recording" and eng.trial_buffer is not None and eng.trial_buffer_cam2 is not None

    for i in range(20):
        pf = PoseFrame(
            timestamp_s=i * 0.1,
            points={
                "left_shoulder": (0.42, 0.24),
                "right_shoulder": (0.58, 0.24),
                "left_hip": (0.44, 0.54),
                "right_hip": (0.56, 0.54),
                "left_ankle": (0.45, 0.88),
                "right_ankle": (0.55, 0.88),
            },
            aspect_ratio=4 / 3,
        )
        eng.trial_buffer.append(pf)
        eng.trial_buffer_cam2.append(pf)

    code, _, body = asyncio.run(_asgi_request(app, "POST", "/api/session/stop"))
    assert code == 200
    st = json.loads(body.decode("utf-8"))
    assert st["phase"] == "idle"
    assert st["stations"]["balance"]["completed"] is True
    assert st["stations"]["balance"]["metrics"]["dual_camera_active"] is True


def test_api_analytics_downsampling_and_exact_fusion_contributions() -> None:
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    # Populate all 4 stations with realistic time-series signals (including 1500-point audio RMS)
    audio_t = [round(i * 0.01, 3) for i in range(1500)]
    audio_rms = [0.004] * 1500
    audio_rms[150] = 0.145  # short voice burst peak that block-max downsampling MUST preserve!

    with eng._lock:
        eng.tasks_state = {
            "gaze": TaskResult(
                "gaze",
                True,
                40.0,
                0.95,
                15.0,
                metrics={"social_gaze_ratio": 0.60, "calib_target_yaw_deg": 15.0},
                series={"t_s": [0.0, 5.0, 10.0, 15.0], "yaw_deg": [1.0, -20.0, 2.0, 18.0], "on_screen": [1.0, 0.0, 1.0, 0.0]},
            ),
            "stimming": TaskResult(
                "stimming",
                True,
                30.0,
                0.92,
                15.0,
                metrics={"episode_count": 1, "dominant_freq_hz": 2.1, "stimming_ratio": 0.2},
                series={"t_s": [1.5, 4.5, 7.5, 10.5], "periodicity_ratio": [0.18, 0.55, 0.22, 0.15]},
            ),
            "audio": TaskResult(
                "audio",
                True,
                80.0,
                0.85,
                15.0,
                metrics={"cue_count": 3, "responded_count": 1, "noise_floor_rms": 0.005},
                series={"t_s": audio_t, "rms": audio_rms},
            ),
            "balance": TaskResult(
                "balance",
                True,
                60.0,
                0.88,
                15.0,
                metrics={"sway_std_norm": 0.14, "mean_shoulder_tilt_deg": 11.0, "step_off_count": 0},
                series={"t_s": [0.0, 5.0, 10.0, 15.0], "lateral_sway_norm": [0.02, -0.18, 0.15, -0.04]},
            ),
        }
        eng._refresh_report_locked("live")

    async def _check() -> None:
        code, _, body = await _asgi_request(app, "GET", "/api/analytics")
        assert code == 200
        an = json.loads(body.decode("utf-8"))

        # Weighted fusion math: 0.30*40 + 0.30*30 + 0.25*80 + 0.15*60 = 12 + 9 + 20 + 9 = 50.0%
        fus = an["fusion"]
        assert fus["overall_risk_score"] == 50.0
        assert fus["overall_risk_band"] == "Medium Risk"
        assert abs(sum(it["weighted_contribution"] for it in fus["items"]) - 50.0) <= 0.1
        assert "50.0%" in fus["formula_text"]

        # Audio 1500-point series is downsampled to <= 600 points while preserving the 0.145 peak!
        aud_s = an["stations"]["audio"]["series"]
        assert 200 < len(aud_s["t_s"]) <= 600 and len(aud_s["rms"]) == len(aud_s["t_s"])
        assert max(aud_s["rms"]) >= 0.14
        assert an["stations"]["audio"]["thresholds"]["cue_times_s"] == [1.0, 5.5, 10.0]

        # Print-data endpoint embeds analytics cleanly
        code_p, _, body_p = await _asgi_request(app, "GET", "/api/export/print-data")
        assert code_p == 200
        pdata = json.loads(body_p.decode("utf-8"))
        assert pdata["analytics"]["fusion"]["overall_risk_score"] == 50.0

    asyncio.run(_check())


def test_five_point_2d_calibration_combined_lock_and_vertical_gaze_scoring() -> None:
    from senseguard.modules.gaze import GazeFrameObservation, _is_gaze_on_screen, score_gaze_observations
    from senseguard.reporting.pdf_export import _technical_metric_lines
    from senseguard.web.engine import AutoCalibrator, compute_gaze_live_telemetry

    cal = AutoCalibrator(
        target_yaw_deg=15.0,
        target_pitch_deg=10.0,
        hold_required_s=0.6,
        include_vertical=True,
    )
    assert cal.stages == ("center", "left", "right", "up", "down")
    assert cal.total_points == 5

    # Stage 1/5: Center [50%, 50%]
    t = 0.0
    snap = cal.snapshot(t)
    assert snap["stage"] == "center" and snap["total_steps"] == 5
    assert snap["target_screen_x"] == 0.50 and snap["target_screen_y"] == 0.50
    for i in range(4):
        t = i * 0.25
        snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, 0.5, -1.0), t)
    assert snap["stage"] == "left" and snap["target_screen_x"] == 0.10 and snap["target_screen_y"] == 0.50

    # Stage 2/5: Left [10%, 50%] - iris-assisted lock (minimal head turn, clear ocular shift)
    for i in range(4):
        t += 0.25
        snap = cal.update(GazeFrameObservation(t, 0.34, 0.50, -2.0, -1.0), t)
    assert snap["stage"] == "right" and snap["target_screen_x"] == 0.90 and snap["target_screen_y"] == 0.50

    # Stage 3/5: Right [90%, 50%] - same-side gaze MUST be rejected, opposite gaze locks
    t += 0.25
    snap = cal.update(GazeFrameObservation(t, 0.34, 0.50, -2.0, -1.0), t)
    assert snap["stage"] == "right" and snap["aligned"] is False and "opposite" in snap["detail"].lower()
    for i in range(4):
        t += 0.25
        snap = cal.update(GazeFrameObservation(t, 0.66, 0.50, 12.0, -1.0), t)
    assert snap["stage"] == "up" and snap["axis"] == "vertical"
    assert snap["target_screen_x"] == 0.50 and snap["target_screen_y"] == 0.16

    # Stage 4/5: Up [50%, 16%]
    for i in range(4):
        t += 0.25
        snap = cal.update(GazeFrameObservation(t, 0.50, 0.38, 0.5, -11.5), t)
    assert snap["stage"] == "down" and snap["axis"] == "vertical"
    assert snap["target_screen_x"] == 0.50 and snap["target_screen_y"] == 0.80

    # Stage 5/5: Down [50%, 80%] - looking UP again MUST be rejected, looking DOWN completes 5-pt profile
    t += 0.25
    snap = cal.update(GazeFrameObservation(t, 0.50, 0.38, 0.5, -11.5), t)
    assert snap["stage"] == "down" and snap["aligned"] is False and "opposite" in snap["detail"].lower()
    for i in range(4):
        t += 0.25
        snap = cal.update(GazeFrameObservation(t, 0.50, 0.62, 0.5, 9.5), t)

    assert cal.completed is True and cal.profile is not None
    prof = cal.profile
    assert prof.calibrated is True
    assert prof.degree_verified is True
    assert prof.vertical_verified is True
    assert prof.calib_points == 5
    assert prof.calibration_rms_deg is not None and prof.calibration_rms_deg >= 0.0
    assert snap["stage"] == "done" and snap["vertical_verified"] is True and snap["calib_points"] == 5

    # Verify 2D vertical scoring: looking down with straight head MUST be caught as off-screen!
    gaze_cfg = {"iris_margin_ratio": 0.18, "max_yaw_deg": 22.0, "max_pitch_deg": 18.0, "min_detection_ratio": 0.40}
    on_center, _ = _is_gaze_on_screen(0.50, 0.5, -1.0, prof, gaze_cfg, iris_y=0.50)
    on_drop_eyes, _ = _is_gaze_on_screen(0.50, 0.5, -1.0, prof, gaze_cfg, iris_y=0.86)
    assert on_center is True
    assert on_drop_eyes is False

    # Verify compute_gaze_live_telemetry maps calibrated vertical extremes cleanly
    tel_down = compute_gaze_live_telemetry(
        GazeFrameObservation(1.0, 0.50, 0.86, 0.5, -1.0),
        on_screen=False,
        profile=prof,
        face_box={"cx": 0.5, "cy": 0.5, "w": 0.3, "h": 0.4},
        rolling_on_pct=50.0,
    )
    assert tel_down["direction"] == "Looking Down" and tel_down["gaze_y"] > 0.90

    # Verify metrics & PDF technical line expose 5-pt 2D RMS metadata
    obs_list = [
        GazeFrameObservation(i * 0.2, 0.50, 0.50 if i < 5 else 0.86, 0.5, -1.0)
        for i in range(10)
    ]
    res = score_gaze_observations(obs_list, total_frames=10, duration_s=2.0, calib=prof, cfg=gaze_cfg)
    assert res.completed is True
    assert abs(float(res.metrics["social_gaze_ratio"]) - 0.5) < 1e-6
    assert res.metrics["vertical_verified"] is True
    assert res.metrics["calib_points"] == 5
    assert "calib_rms_deg" in res.metrics
    tech_lines = _technical_metric_lines("gaze", res)
    assert any("5-pt 2D (RMS" in ln for ln in tech_lines)


def test_two_stage_face_scan_x_layout_affine_and_manual_capture() -> None:
    from senseguard.modules.gaze import GazeFrameObservation, _is_gaze_on_screen, score_gaze_observations
    from senseguard.reporting.pdf_export import _technical_metric_lines
    from senseguard.web.engine import AutoCalibrator, compute_gaze_live_telemetry, evaluate_face_position

    # Strict outline containment & upright head-roll rejection on Stage 1
    ok_half, msg_half = evaluate_face_position({"cx": 0.36, "cy": 0.46, "w": 0.24, "h": 0.40}, 0.0)
    assert ok_half is False and "right" in msg_half.lower()
    ok_edge, _ = evaluate_face_position({"cx": 0.44, "cy": 0.46, "w": 0.30, "h": 0.40}, 0.0)
    assert ok_edge is False
    ok_tilt, msg_tilt = evaluate_face_position({"cx": 0.50, "cy": 0.46, "w": 0.24, "h": 0.40, "roll_deg": 22.0}, 0.0)
    assert ok_tilt is False and "upright" in msg_tilt.lower()

    good_box = {"cx": 0.50, "cy": 0.46, "w": 0.24, "h": 0.44, "roll_deg": 1.5}
    cal = AutoCalibrator(
        mode="two_stage_5pt",
        face_scan_hold_s=1.5,
        hold_required_s=1.0,
        settle_delay_s=0.25,
        lock_flash_s=0.35,
    )
    assert cal.stages == ("face_scan", "center", "top_left", "top_right", "bottom_left", "bottom_right")

    # Stage 1 MUST immediately reset progress to 0% if face drifts half-outside or tilts
    cal.update(GazeFrameObservation(0.0, 0.50, 0.50, 0.4, -2.0), 0.0, face_box=good_box)
    s_mid = cal.update(GazeFrameObservation(0.5, 0.50, 0.50, 0.4, -2.0), 0.5, face_box=good_box)
    assert s_mid["hold_progress"] > 0.25
    s_out = cal.update(GazeFrameObservation(0.55, 0.50, 0.50, 0.4, -2.0), 0.55, face_box={"cx": 0.36, "cy": 0.46, "w": 0.24, "h": 0.40})
    assert s_out["aligned"] is False and s_out["hold_progress"] == 0.0

    # Stage 1: Face Biometric Scan (1.5 s) with realistic Pi pitch (-18.6 deg in OpenGL +Y=up)
    t = 1.0
    for i in range(8):
        t = round(1.0 + i * 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, -1.3, -18.6), t, face_box=good_box)
    assert snap["stage"] == "face_scan" and snap["just_locked"] is True and snap["hold_progress"] == 1.0
    t = round(t + 0.40, 3)
    snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, -1.3, -18.6), t, face_box=good_box)
    assert snap["stage"] == "center" and snap["target_screen_x"] == 0.50 and snap["target_screen_y"] == 0.50

    # Stage 2.1: Center (0.25s settle + 1.0s fill + blink frame immunity -> 0.35s 100% locked flash -> advance)
    for idx in range(5):
        t = round(t + 0.25, 3)
        if idx == 2:
            # Mid-hold eye blink (ear=0.08, wild iris_y=0.92) MUST be ignored cleanly without resetting hold!
            cal.update(GazeFrameObservation(t - 0.05, 0.50, 0.92, -1.3, -18.6, ear=0.08), t - 0.05, face_box=good_box)
        snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, -1.3, -18.6), t, face_box=good_box)
    assert snap["stage"] == "center" and snap["just_locked"] is True and snap["hold_progress"] == 1.0
    t = round(t + 0.20, 3)
    snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, -1.3, -18.6), t, face_box=good_box)
    assert snap["stage"] == "center" and snap["just_locked"] is True  # still holding visible 0.35s flash
    t = round(t + 0.20, 3)
    snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, -1.3, -18.6), t, face_box=good_box)
    assert snap["stage"] == "top_left" and snap["target_screen_x"] == 0.12 and snap["target_screen_y"] == 0.16

    # Stage 2.2: Top-Left MUST NOT lock while staring straight at center or looking right!
    for _ in range(5):
        t = round(t + 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.50, 0.50, -1.3, -18.6), t, face_box=good_box)
    assert snap["stage"] == "top_left" and snap["aligned"] is False and snap["hold_progress"] == 0.0
    t = round(t + 0.25, 3)
    snap = cal.update(GazeFrameObservation(t, 0.62, 0.45, 9.0, -11.0), t, face_box=good_box)
    assert snap["stage"] == "top_left" and snap["aligned"] is False and "left" in snap["detail"].lower()

    # Now look steadily at Top-Left (OpenGL +Y=up -> looking UP is less negative pitch: -11.0 vs -18.6)
    for _ in range(8):
        t = round(t + 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.38, 0.45, -11.3, -11.0), t, face_box=good_box)
        if snap["just_locked"]:
            break
    assert snap["stage"] == "top_left" and snap["just_locked"] is True
    t = round(t + 0.40, 3)
    snap = cal.update(GazeFrameObservation(t, 0.38, 0.45, -11.3, -11.0), t, face_box=good_box)
    assert snap["stage"] == "top_right" and snap["target_screen_x"] == 0.88 and snap["target_screen_y"] == 0.16

    # Stage 2.3: Top-Right via instant manual operator capture (Spacebar / click override)
    t = round(t + 0.30, 3)
    cal.update(GazeFrameObservation(t, 0.62, 0.45, 8.7, -11.0), t, face_box=good_box)
    ok_cap, _ = cal.capture_now(t)
    assert ok_cap is True
    assert cal.snapshot(t)["just_locked"] is True and cal.snapshot(t)["hold_progress"] == 1.0
    t = round(t + 0.40, 3)
    snap = cal.update(GazeFrameObservation(t, 0.62, 0.45, 8.7, -11.0), t, face_box=good_box)
    assert snap["stage"] == "bottom_left" and snap["target_screen_x"] == 0.12 and snap["target_screen_y"] == 0.82

    # Stage 2.4: Bottom-Left MUST reject staying at Top-Left vertical height (relative Top-vs-Bottom gate!)
    for _ in range(3):
        t = round(t + 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.38, 0.45, -11.3, -11.0), t, face_box=good_box)
    assert snap["stage"] == "bottom_left" and snap["aligned"] is False and "lower" in snap["detail"].lower()

    # Now drop eyes & pitch lower (iris_y=0.55, pitch=-26.0 in OpenGL +Y=up) -> locks cleanly!
    for _ in range(8):
        t = round(t + 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.38, 0.55, -11.3, -26.0), t, face_box=good_box)
        if snap["just_locked"]:
            break
    assert snap["stage"] == "bottom_left" and snap["just_locked"] is True
    t = round(t + 0.40, 3)
    snap = cal.update(GazeFrameObservation(t, 0.38, 0.55, -11.3, -26.0), t, face_box=good_box)
    assert snap["stage"] == "bottom_right" and snap["target_screen_x"] == 0.88 and snap["target_screen_y"] == 0.82

    # Stage 2.5: Bottom-Right MUST also reject staying at Top-Right height, then lock when lowered
    for _ in range(3):
        t = round(t + 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.62, 0.45, 8.7, -11.0), t, face_box=good_box)
    assert snap["stage"] == "bottom_right" and snap["aligned"] is False and "lower" in snap["detail"].lower()

    for _ in range(8):
        t = round(t + 0.25, 3)
        snap = cal.update(GazeFrameObservation(t, 0.62, 0.55, 8.7, -26.0), t, face_box=good_box)
        if snap["just_locked"]:
            break
    assert snap["just_locked"] is True
    t = round(t + 0.40, 3)
    snap = cal.update(GazeFrameObservation(t, 0.62, 0.55, 8.7, -26.0), t, face_box=good_box)

    assert cal.completed is True and cal.profile is not None
    prof = cal.profile
    assert prof.has_affine_x is True and prof.has_affine_y is True
    assert prof.affine_x_weights is not None and len(prof.affine_x_weights) == 3
    assert prof.affine_y_weights is not None and len(prof.affine_y_weights) == 3
    assert prof.affine_x_weights[1] >= 0.0 and prof.affine_x_weights[2] >= 0.0
    assert prof.affine_y_weights[1] >= 0.0 and prof.affine_y_weights[2] >= 0.0
    assert prof.degree_verified is True and prof.vertical_verified is True
    assert prof.affine_err_x_pct is not None and prof.affine_err_x_pct < 5.0
    assert prof.affine_err_y_pct is not None and prof.affine_err_y_pct < 5.0

    # Verify decoupled 2D screen prediction & on-screen scoring across corners vs off-screen gaze
    pred_tl = prof.predict_screen_xy(0.38, 0.45, -11.3, -11.0)
    pred_br = prof.predict_screen_xy(0.62, 0.55, 8.7, -26.0)
    assert pred_tl is not None and abs(pred_tl[0] - 0.12) < 0.08 and abs(pred_tl[1] - 0.16) < 0.08
    assert pred_br is not None and abs(pred_br[0] - 0.88) < 0.08 and abs(pred_br[1] - 0.82) < 0.08
    gaze_cfg = {"iris_margin_ratio": 0.18, "max_yaw_deg": 22.0, "max_pitch_deg": 18.0, "min_detection_ratio": 0.40}
    on_tl, _ = _is_gaze_on_screen(0.38, -11.3, -11.0, prof, gaze_cfg, iris_y=0.45)
    on_far_down, _ = _is_gaze_on_screen(0.50, -1.3, -38.0, prof, gaze_cfg, iris_y=0.72)
    assert on_tl is True and on_far_down is False

    # Verify live telemetry uses decoupled 2D affine screen projection directly
    tel_tl = compute_gaze_live_telemetry(
        GazeFrameObservation(1.0, 0.38, 0.45, -11.3, -11.0),
        on_screen=True,
        profile=prof,
        face_box=good_box,
        rolling_on_pct=100.0,
    )
    assert abs(tel_tl["gaze_x"] - 0.12) < 0.08 and abs(tel_tl["gaze_y"] - 0.16) < 0.08

    # Verify EAR blink immunity & PDF per-axis X/Y error line
    obs_list = [
        GazeFrameObservation(i * 0.2, 0.50, 0.90 if i == 4 else 0.50, -1.3, -18.6, ear=0.09 if i == 4 else 0.28)
        for i in range(10)
    ]
    res = score_gaze_observations(obs_list, total_frames=10, duration_s=2.0, calib=prof, cfg=gaze_cfg)
    assert res.metrics["calib_model"] == "affine_2d"
    assert float(res.metrics["social_gaze_ratio"]) == 1.0  # single blink MUST NOT cause false aversion!
    assert any("5-pt 2D Affine (X" in ln for ln in _technical_metric_lines("gaze", res))

    # Regression for live Pi glasses glare: noisy/flat Y fails per-axis Y gate while clean X stays active!
    from senseguard.modules.gaze import fit_affine_2d_calibration

    flat_y_prof = fit_affine_2d_calibration(
        {
            "center": ((0.50, 0.50), [GazeFrameObservation(0.0, 0.50, 0.50, -1.3, -18.6)]),
            "top_left": ((0.12, 0.16), [GazeFrameObservation(1.0, 0.38, 0.50, -11.3, -18.5)]),
            "top_right": ((0.88, 0.16), [GazeFrameObservation(2.0, 0.62, 0.50, 8.7, -18.7)]),
            "bottom_left": ((0.12, 0.82), [GazeFrameObservation(3.0, 0.38, 0.50, -11.3, -18.6)]),
            "bottom_right": ((0.88, 0.82), [GazeFrameObservation(4.0, 0.62, 0.50, 8.7, -18.6)]),
        }
    )
    assert flat_y_prof.has_affine_x is True and flat_y_prof.has_affine_y is False
    # Dead-center gaze with wild iris_y noise MUST stay 100% on-screen (zero cross-axis leakage!)
    noisy_center = [
        GazeFrameObservation(i * 0.2, 0.51, 0.50 + (0.09 if i % 2 else -0.09), -1.0, -18.4)
        for i in range(10)
    ]
    res_flat_y = score_gaze_observations(noisy_center, total_frames=10, duration_s=2.0, calib=flat_y_prof, cfg=gaze_cfg)
    assert res_flat_y.metrics["calib_model"] == "affine_x_pitch_y"
    assert float(res_flat_y.metrics["social_gaze_ratio"]) == 1.0

    # Verify API route POST /api/session/calib-capture & neutral calibrating speedometer
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)
    eng.start_station("gaze", force_calibrate=True)
    st0 = eng.get_state()
    assert st0["phase"] == "calibrating"
    assert st0["speedometer"]["mode"] == "CALIBRATING" and st0["speedometer"]["score"] == 0.0
    assert eng.auto_calibrator is not None
    eng.auto_calibrator.update(GazeFrameObservation(0.0, 0.50, 0.50, 0.0, -18.0), 0.0, face_box=good_box)

    code, _, body = asyncio.run(_asgi_request(app, "POST", "/api/session/calib-capture"))
    assert code == 200
    st1 = json.loads(body.decode("utf-8"))
    assert st1["calibration"]["just_locked"] is True and st1["calibration"]["hold_progress"] == 1.0


def test_neural_blendshape_ocular_tracking_and_live_arrow_deflection() -> None:
    import types
    import numpy as np
    from senseguard.modules.gaze import (
        LEFT_EYE_CORNERS,
        LEFT_EYE_LIDS,
        LEFT_IRIS_RING,
        RIGHT_EYE_CORNERS,
        RIGHT_EYE_LIDS,
        RIGHT_IRIS_RING,
        process_gaze_result,
    )
    from senseguard.schemas import CalibrationProfile
    from senseguard.web.engine import _gaze_arrow_vector, compute_gaze_live_telemetry

    def _make_lm(x: float, y: float) -> Any:
        return types.SimpleNamespace(x=x, y=y, z=0.0)

    def _make_result(bs_scores: dict[str, float]) -> Any:
        lms = [_make_lm(0.5, 0.5) for _ in range(478)]
        # Centered neutral eye landmarks (zero geometric movement to prove neural blendshapes drive gaze!)
        lms[LEFT_EYE_CORNERS[0]], lms[LEFT_EYE_CORNERS[1]] = _make_lm(0.56, 0.45), _make_lm(0.64, 0.45)
        lms[LEFT_EYE_LIDS[0]], lms[LEFT_EYE_LIDS[1]] = _make_lm(0.60, 0.44), _make_lm(0.60, 0.46)
        for i in LEFT_IRIS_RING:
            lms[i] = _make_lm(0.60, 0.45)
        lms[RIGHT_EYE_CORNERS[0]], lms[RIGHT_EYE_CORNERS[1]] = _make_lm(0.36, 0.45), _make_lm(0.44, 0.45)
        lms[RIGHT_EYE_LIDS[0]], lms[RIGHT_EYE_LIDS[1]] = _make_lm(0.40, 0.44), _make_lm(0.40, 0.46)
        for i in RIGHT_IRIS_RING:
            lms[i] = _make_lm(0.40, 0.45)
        bs = [types.SimpleNamespace(category_name=k, score=v) for k, v in bs_scores.items()]
        return types.SimpleNamespace(
            face_landmarks=[lms],
            facial_transformation_matrixes=[np.eye(4, dtype=np.float64)],
            face_blendshapes=[bs],
        )

    prof = CalibrationProfile()
    cfg = {"iris_margin_ratio": 0.18, "max_yaw_deg": 22.0, "max_pitch_deg": 18.0}
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    box = {"cx": 0.50, "cy": 0.46, "w": 0.24, "h": 0.40}

    obs_left, _, _ = process_gaze_result(_make_result({"eyeLookInLeft": 0.75, "eyeLookOutRight": 0.75}), frame, 0.1, prof, cfg)
    obs_right, _, _ = process_gaze_result(_make_result({"eyeLookInRight": 0.75, "eyeLookOutLeft": 0.75}), frame, 0.2, prof, cfg)
    obs_up, _, _ = process_gaze_result(_make_result({"eyeLookUpLeft": 0.75, "eyeLookUpRight": 0.75}), frame, 0.3, prof, cfg)
    obs_down, _, _ = process_gaze_result(_make_result({"eyeLookDownLeft": 0.75, "eyeLookDownRight": 0.75}), frame, 0.4, prof, cfg)
    obs_blink, _, _ = process_gaze_result(_make_result({"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.85, "eyeLookUpLeft": 0.0}), frame, 0.5, prof, cfg)

    assert obs_left is not None and obs_right is not None and obs_up is not None and obs_down is not None and obs_blink is not None
    assert obs_left.iris_x < 0.35 and obs_right.iris_x > 0.65
    assert obs_up.iris_y < 0.32 and obs_down.iris_y > 0.68
    assert obs_blink.is_blink is True

    # Pure eye-only movement (zero head turn!) MUST deflect arrows strongly (>40 px) and move 2D reticle cleanly
    gx_l, _ = _gaze_arrow_vector(obs_left, prof, 80.0)
    gx_r, _ = _gaze_arrow_vector(obs_right, prof, 80.0)
    _, gy_u = _gaze_arrow_vector(obs_up, prof, 80.0)
    _, gy_d = _gaze_arrow_vector(obs_down, prof, 80.0)
    assert gx_l < -40.0 and gx_r > 40.0
    assert gy_u < -40.0 and gy_d > 40.0

    tel_up = compute_gaze_live_telemetry(obs_up, True, prof, box, 100.0)
    tel_down = compute_gaze_live_telemetry(obs_down, True, prof, box, 100.0)
    tel_left = compute_gaze_live_telemetry(obs_left, True, prof, box, 100.0)
    tel_right = compute_gaze_live_telemetry(obs_right, True, prof, box, 100.0)
    assert tel_up["gaze_y"] < 0.20 and tel_down["gaze_y"] > 0.80
    assert tel_left["gaze_x"] < 0.20 and tel_right["gaze_x"] > 0.80


def test_intro_welcome_reminder_and_child_setup_onboarding(tmp_path: Any) -> None:
    from openpyxl import Workbook, load_workbook
    from senseguard.reporting.excel_export import upsert_session_to_excel

    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    async def _run() -> None:
        code, hdrs, body = await _asgi_request(app, "GET", "/")
        assert code == 200
        assert "no-cache" in hdrs.get("cache-control", "")
        html = body.decode("utf-8")
        assert "/static/styles.css?v=" in html
        assert "/static/app.js?v=" in html
        assert 'id="viewIntro"' in html
        assert "sg-intro-topbar" in html and "sg-intro-strip" in html
        assert "Thank you for choosing SenseGuard" in html
        assert 'id="introReminderHeading"' in html and "Reminder" in html
        assert "does not determine whether a child has autism" in html
        assert "Professional clinical" in html
        assert 'id="btnIntroStart"' in html and "Start Screening" in html
        assert 'id="introStepOverview"' in html and 'id="introHwCameras"' in html and 'id="introHwMic"' in html
        assert 'id="introSetupForm"' in html and 'id="inpIntroChildId"' in html
        assert 'id="introRequiredNote"' in html and "Fields marked with * must be filled" in html
        assert 'id="inpIntroGender"' in html
        for opt in ("Male", "Female", "Other", "Prefer not to say"):
            assert f'value="{opt}"' in html
        assert "<summary>Advanced Session Options</summary>" in html
        assert "sg-reminder-box" not in html  # zero shaded AI alert box

        # Intro section must NOT have camera preview, Age 2-6, weights, or engineer jargon
        intro_slice = html[html.index('id="viewIntro"') : html.index('id="viewLive"')]
        assert "introCamCanvas" not in intro_slice and "introCamMjpeg" not in intro_slice
        assert "Ages 2" not in intro_slice and "Age (2" not in intro_slice
        for wt in ("30%", "25%", "15%"):
            assert wt not in intro_slice
        for jargon in ("FFT", "F0 IQR", "5-pt 2D", "Dual-cam", "Raspberry Pi"):
            assert jargon not in intro_slice
        for color_cls in ("sg-strip-sky", "sg-strip-marigold", "sg-strip-sage", "sg-strip-coral"):
            assert color_cls in intro_slice
        assert 'id="introStationsHeading"' in intro_slice
        assert "The screening test consists of the following:" in intro_slice
        assert "sg-strip-desc-wrap" in intro_slice and 'tabindex="0"' in intro_slice
        assert "looks at and follows visual cues" in intro_slice
        assert "repeated hand, arm, or body movements" in intro_slice
        assert "gentle chimes and natural voice tone" in intro_slice
        assert "walking steadiness, posture, and balance" in intro_slice
        assert 'min="1"' in intro_slice and 'max="99"' in intro_slice
        assert 'id="inpIntroChildId"' in intro_slice and 'value=""' in intro_slice
        assert 'autocomplete="off"' in intro_slice
        assert 'id="introSetupForm"' in intro_slice
        assert 'id="inpChildId"' in html and 'autocomplete="off"' in html
        assert 'id="profNameVal"' in html and 'id="profAgeVal"' in html and 'id="profGenderVal"' in html
        for sid in ("sumNameVal", "sumAgeVal", "sumGenderVal", "sumSessionVal", "sumDateVal"):
            assert f'id="{sid}"' in html

        code_css, hdrs_css, body_css = await _asgi_request(app, "GET", "/static/styles.css")
        assert code_css == 200 and "no-cache" in hdrs_css.get("cache-control", "")
        css_txt = body_css.decode("utf-8")
        assert '"Fraunces"' in css_txt and '"Plus Jakarta Sans"' in css_txt
        assert "@keyframes sgReminderBreath" in css_txt
        assert ".sg-intro-strip-cell:hover .sg-strip-desc-wrap" in css_txt

        for font_path in ("/static/fonts/fraunces-latin.woff2", "/static/fonts/plus-jakarta-sans-latin.woff2"):
            code_f, _, body_f = await _asgi_request(app, "GET", font_path)
            assert code_f == 200 and body_f.startswith(b"wOF2")

        code_js, hdrs_js, body_js = await _asgi_request(app, "GET", "/static/app.js")
        assert code_js == 200 and "no-cache" in hdrs_js.get("cache-control", "")
        assert "hardenPrivateInputs" in body_js.decode("utf-8")

        code_s, _, body_s = await _asgi_request(
            app,
            "POST",
            "/api/settings",
            json_body={
                "child_id": "AMIR-02",
                "age_years": 22,
                "gender": "Female",
                "trial_duration_s": 20,
                "target_calib_deg": 15,
                "custom_file_name": "amir_run1",
                "record_videos": True,
                "toddler_auto_skip": False,
                "auto_hdmi_stim": True,
            },
        )
        assert code_s == 200
        st = json.loads(body_s.decode("utf-8"))
        assert st["child_id"] == "AMIR-02"
        assert st["age_years"] == 22
        assert st["gender"] == "Female"
        assert st["settings"]["trial_duration_s"] == 20.0
        assert st["custom_file_name"] == "amir_run1"

        # Verify Gender persists into fused report, JSON, PDF, and non-destructive Excel migration
        with eng._lock:
            eng._finish_station_locked(
                "gaze",
                TaskResult("gaze", True, 20.0, 0.94, 15.0, metrics={"social_gaze_ratio": 0.80}),
            )
        assert eng.latest_report is not None and eng.latest_report.gender == "Female"

        code_j, _, body_j = await _asgi_request(app, "GET", "/api/export/json")
        assert code_j == 200 and json.loads(body_j.decode("utf-8"))["gender"] == "Female"

        code_p, _, body_p = await _asgi_request(app, "GET", "/api/export/pdf")
        assert code_p == 200 and body_p.startswith(b"%PDF-")

        # Legacy Excel workbook without Gender column must preserve prior rows on migration
        legacy_xlsx = tmp_path / "legacy_records.xlsx"
        wb_old = Workbook()
        ws_old = wb_old.active
        ws_old.title = "Sessions_Summary"
        ws_old.append(["Created_UTC", "Session_ID", "Child_ID", "Age_Years", "Source_Mode"])
        ws_old.append(["2026-01-01 00:00:00", "OLD-01", "LEGACY-CHILD", 4, "live"])
        wb_old.save(legacy_xlsx)

        upsert_session_to_excel(eng.latest_report, legacy_xlsx)
        wb_new = load_workbook(legacy_xlsx)
        ws_new = wb_new["Sessions_Summary"]
        headers = [ws_new.cell(1, c).value for c in range(1, ws_new.max_column + 1)]
        assert "Gender" in headers
        assert ws_new.max_row == 3
        assert ws_new.cell(2, 2).value == "OLD-01" and ws_new.cell(2, 3).value == "LEGACY-CHILD"
        gender_col = headers.index("Gender") + 1
        assert ws_new.cell(3, gender_col).value == "Female"

    asyncio.run(_run())


def test_thermal_receipt_formatting_api_and_auto_print_dedup(tmp_path: Any, monkeypatch: Any) -> None:
    import time as _time
    from senseguard.fusion.scoring import fuse_session
    from senseguard.reporting.thermal_printer import (
        ESC_ALIGN_CENTER,
        ESC_BOLD_ON,
        ESC_INIT,
        GS_SIZE_DOUBLE_H,
        GS_SIZE_DOUBLE_WH,
        build_thermal_test_receipt,
        format_thermal_receipt,
    )

    prefs_file = tmp_path / "hw_prefs.json"
    monkeypatch.setenv("SENSEGUARD_HARDWARE_PREFS", str(prefs_file))
    mock_dev = tmp_path / "rfcomm0_mock"
    mock_dev.write_bytes(b"")

    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    # 1. Pure formatter verification: strict 32-col ASCII, ESC/POS bytes, Thank-you above REMINDER
    sample_tasks = {
        "gaze": TaskResult(
            "gaze",
            True,
            22.0,
            0.95,
            15.0,
            metrics={"social_gaze_ratio": 0.78, "aversion_count": 2},
        ),
        "stimming": TaskResult(
            "stimming",
            True,
            91.1,
            0.91,
            15.0,
            metrics={"dominant_freq_hz": 2.0, "episode_count": 3},
        ),
        "audio": TaskResult(
            "audio",
            True,
            14.2,
            0.88,
            15.0,
            metrics={"cue_count": 3, "responded_count": 2, "response_latency_ms": 620.0, "f0_iqr_hz": 28.0},
        ),
        "balance": TaskResult(
            "balance",
            True,
            41.8,
            0.90,
            15.0,
            metrics={"sway_std_norm": 0.11, "step_off_count": 1, "dual_camera_active": True},
        ),
    }
    rep = fuse_session(sample_tasks, eng.cfg.fusion, child_id="Peter — Demo", age_years=8, gender="Male")
    receipt = format_thermal_receipt(rep, low_max=33.0, medium_max=66.0, columns=32)
    assert receipt.escpos_bytes.startswith(ESC_INIT)
    assert ESC_ALIGN_CENTER in receipt.escpos_bytes
    assert ESC_BOLD_ON in receipt.escpos_bytes
    assert GS_SIZE_DOUBLE_WH in receipt.escpos_bytes
    assert GS_SIZE_DOUBLE_H in receipt.escpos_bytes
    assert receipt.escpos_bytes.endswith(b"\n" * 5)
    assert all(len(ln) <= 32 for ln in receipt.preview_text.splitlines())
    assert all(ord(ch) < 128 for ch in receipt.preview_text)
    assert "Name   : Peter - Demo" in receipt.preview_text
    assert "Age    : 8 years" in receipt.preview_text
    assert "Gender : Male" in receipt.preview_text
    assert "1A Eye Gaze :  22.0%  Low" in receipt.preview_text
    assert "1B Movement :  91.1%  High" in receipt.preview_text
    assert "Thank you for choosing" in receipt.preview_text
    assert "SenseGuard!" in receipt.preview_text
    idx_thanks = receipt.preview_text.index("Thank you for choosing")
    idx_reminder = receipt.preview_text.index("REMINDER")
    assert idx_thanks < idx_reminder

    test_slip = build_thermal_test_receipt(device_label="/dev/rfcomm0", columns=32)
    assert test_slip.escpos_bytes.startswith(ESC_INIT)
    assert all(len(ln) <= 32 for ln in test_slip.preview_text.splitlines())
    assert "12345678901234567890123456789012" in test_slip.preview_text

    # 2. End-to-end API, UI markup, hardware discovery, auto-print on Summary, and dedup
    async def _run() -> None:
        code_html, _, body_html = await _asgi_request(app, "GET", "/")
        html = body_html.decode("utf-8")
        assert code_html == 200
        for el_id in ("btnPrintThermal", "selThermalPrinter", "btnTestPrinter", "chkAutoPrintThermal"):
            assert f'id="{el_id}"' in html

        # Configure mock printer path + auto_print_thermal=True
        code_cfg, _, body_cfg = await _asgi_request(
            app,
            "POST",
            "/api/settings",
            json_body={
                "child_id": "Peter",
                "age_years": 8,
                "gender": "Male",
                "thermal_printer_device": str(mock_dev),
                "auto_print_thermal": True,
            },
        )
        assert code_cfg == 200
        st_cfg = json.loads(body_cfg.decode("utf-8"))
        assert st_cfg["settings"]["thermal_printer_device"] == str(mock_dev)
        assert st_cfg["settings"]["auto_print_thermal"] is True

        # Empty session refuses manual thermal print cleanly (400)
        code_empty, _, _ = await _asgi_request(app, "POST", "/api/export/thermal-print")
        assert code_empty == 400

        # Hardware listing includes configured mock printer & test-printer writes test slip
        code_hw, _, body_hw = await _asgi_request(app, "GET", "/api/hardware")
        assert code_hw == 200
        hw = json.loads(body_hw.decode("utf-8"))
        assert hw["resolved_thermal_printer"] == str(mock_dev)
        assert any(p["path"] == str(mock_dev) for p in hw["thermal_printers"])

        code_tp, _, body_tp = await _asgi_request(app, "POST", "/api/hardware/test-printer")
        assert code_tp == 200
        tp_data = json.loads(body_tp.decode("utf-8"))
        assert tp_data["ok"] is True and tp_data["bytes_sent"] > 100
        assert b"Thermal Printer Test OK" in mock_dev.read_bytes()

        # Clear mock file and trigger automatic Summary transition from smart flow finishing Balance
        mock_dev.write_bytes(b"")
        with eng._lock:
            eng.smart_flow_active = True
            eng.tasks_state["gaze"] = sample_tasks["gaze"]
            eng._finish_station_locked("balance", sample_tasks["balance"])
            assert eng.active_step == "report"

        # Wait briefly for daemon auto-print thread to finish writing
        deadline = _time.monotonic() + 3.0
        while _time.monotonic() < deadline:
            if eng.thermal_print_status.get("status") == "printed":
                break
            _time.sleep(0.02)

        assert eng.thermal_print_status["status"] == "printed"
        assert eng.thermal_print_status["mode"] == "auto"
        auto_bytes = mock_dev.read_bytes()
        assert auto_bytes.startswith(ESC_INIT)
        assert b"Thank you for choosing" in auto_bytes
        assert b"REMINDER" in auto_bytes
        seq_after_auto = eng.thermal_print_status["seq"]

        # Re-selecting Summary with identical report MUST NOT duplicate-print
        mock_dev.write_bytes(b"")
        code_rep, _, _ = await _asgi_request(app, "POST", "/api/step/report")
        assert code_rep == 200
        _time.sleep(0.08)
        assert mock_dev.read_bytes() == b""
        assert eng.thermal_print_status["seq"] == seq_after_auto

        # Manual Print Thermal Slip button STILL reprints on demand
        code_man, _, body_man = await _asgi_request(app, "POST", "/api/export/thermal-print")
        assert code_man == 200
        man_data = json.loads(body_man.decode("utf-8"))
        assert man_data["ok"] is True and man_data["bytes_sent"] == len(auto_bytes)
        assert b"Peter" in mock_dev.read_bytes()

        # Reset session clears dedup signature so next session auto-prints cleanly
        code_rst, _, _ = await _asgi_request(app, "POST", "/api/session/reset")
        assert code_rst == 200
        assert eng._last_auto_printed_sig is None

    asyncio.run(_run())


def test_station_recording_folders_migration_and_zip_download(tmp_path: Any, monkeypatch: Any) -> None:
    import io
    import zipfile
    import numpy as np
    from senseguard.capture.recorder import (
        STATION_FOLDER_NAMES,
        AsyncVideoRecorder,
        make_recording_output_path,
    )

    monkeypatch.setenv("SENSEGUARD_RECORDINGS_DIR", str(tmp_path))

    # 1. Seed legacy flat files in root SenseGuard_Recordings (like pre-upgrade Pi files)
    legacy_gaze = tmp_path / "20261216_131548_aqq_gaze.mp4"
    legacy_stim = tmp_path / "20261216_131557_aqq_stimming.mp4"
    legacy_audio = tmp_path / "20261216_131611_aqq_audio.wav"
    legacy_bal = tmp_path / "20261216_131648_aqq_balance.mp4"
    legacy_gaze.write_bytes(b"FAKE_MP4_GAZE_LEGACY")
    legacy_stim.write_bytes(b"FAKE_MP4_STIM_LEGACY")
    legacy_audio.write_bytes(b"RIFF_WAV_AUDIO_LEGACY")
    legacy_bal.write_bytes(b"FAKE_MP4_BAL_LEGACY")

    # 2. New recordings save directly inside their own station subfolders
    new_audio = make_recording_output_path(tmp_path, child_id="Peter", station="audio", ext=".wav")
    assert new_audio.parent == tmp_path / STATION_FOLDER_NAMES["audio"]
    new_audio.write_bytes(b"RIFF_WAV_PETER_AUDIO")

    rec = AsyncVideoRecorder(tmp_path, child_id="Peter", station="stimming", target_fps=15.0)
    assert rec.output_dir == tmp_path / STATION_FOLDER_NAMES["stimming"]
    rec.start()
    rec.write_frame(np.full((120, 160, 3), 90, dtype=np.uint8))
    saved_stim = rec.stop()
    assert saved_stim is not None and saved_stim.parent == tmp_path / "1B_Movement"

    # 3. Engine startup automatically migrates all legacy flat files into their station folders
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    assert not legacy_gaze.exists()
    assert (tmp_path / "1A_Eye_Gaze" / legacy_gaze.name).is_file()
    assert (tmp_path / "1B_Movement" / legacy_stim.name).is_file()
    assert (tmp_path / "2_Child_Audio" / legacy_audio.name).is_file()
    assert (tmp_path / "3_Balance_Beam" / legacy_bal.name).is_file()

    async def _run() -> None:
        code_html, _, body_html = await _asgi_request(app, "GET", "/")
        assert code_html == 200 and 'id="videosFoldersHost"' in body_html.decode("utf-8")

        code_list, _, body_list = await _asgi_request(app, "GET", "/api/videos")
        assert code_list == 200
        data = json.loads(body_list.decode("utf-8"))
        groups = {g["station"]: g for g in data["by_station"]}
        assert list(groups.keys()) == ["gaze", "stimming", "audio", "balance"]
        assert groups["gaze"]["folder"] == "1A_Eye_Gaze" and groups["gaze"]["count"] == 1
        assert groups["stimming"]["folder"] == "1B_Movement" and groups["stimming"]["count"] == 2
        assert groups["audio"]["folder"] == "2_Child_Audio" and groups["audio"]["count"] == 2
        assert groups["balance"]["folder"] == "3_Balance_Beam" and groups["balance"]["count"] == 1

        # Station-scoped download succeeds and cross-folder / invalid-folder requests fail with 404
        gaze_url = groups["gaze"]["files"][0]["url"]
        assert gaze_url == f"/api/videos/1A_Eye_Gaze/{legacy_gaze.name}"
        c_ok, _, b_ok = await _asgi_request(app, "GET", gaze_url)
        assert c_ok == 200 and b_ok == b"FAKE_MP4_GAZE_LEGACY"

        c_legacy, _, b_legacy = await _asgi_request(app, "GET", f"/api/videos/{legacy_gaze.name}")
        assert c_legacy == 200 and b_legacy == b"FAKE_MP4_GAZE_LEGACY"

        c_mismatch, _, _ = await _asgi_request(app, "GET", f"/api/videos/1A_Eye_Gaze/{legacy_audio.name}")
        assert c_mismatch == 404

        c_bad_folder, _, _ = await _asgi_request(app, "GET", f"/api/videos/invalid_dir/{legacy_gaze.name}")
        assert c_bad_folder == 404

        # Station folder ZIP download packages ONLY that station's files under <folder>/<filename>
        c_zip, hdrs_zip, body_zip = await _asgi_request(app, "GET", "/api/videos/zip/audio")
        assert c_zip == 200 and "application/zip" in hdrs_zip.get("content-type", "")
        with zipfile.ZipFile(io.BytesIO(body_zip), "r") as zf:
            names = sorted(zf.namelist())
            assert names == sorted([f"2_Child_Audio/{legacy_audio.name}", f"2_Child_Audio/{new_audio.name}"])
            assert zf.read(f"2_Child_Audio/{legacy_audio.name}") == b"RIFF_WAV_AUDIO_LEGACY"

        c_zip_bad, _, _ = await _asgi_request(app, "GET", "/api/videos/zip/unknown")
        assert c_zip_bad == 404

    asyncio.run(_run())


def test_summary_noscroll_dashboard_and_report_detail_modal() -> None:
    eng = SenseGuardWebEngine(enable_camera_loop=False)
    app = create_app(engine=eng)

    async def _run() -> None:
        code_h, _, body_h = await _asgi_request(app, "GET", "/")
        assert code_h == 200
        html = body_h.decode("utf-8")

        report_slice = html[html.index('id="viewReport"') : html.index('id="reportDetailModal"')]
        modal_slice = html[html.index('id="reportDetailModal"') : html.index('id="citePopover"')]

        # Compact header, speedometer centerpiece, single Save & Print card, 4-station strip, 6 side cards
        for req_id in (
            "sumHeaderMeta",
            "sumNameVal",
            "sumAgeVal",
            "sumGenderVal",
            "sumSessionVal",
            "sumDateVal",
            "btnSumReset",
            "btnBackLive",
            "reportNeedle",
            "reportTicks",
            "sumScore",
            "sumBand",
            "sumFusionRef",
            "sumSaveToast",
            "sumDisclaimer",
            "btnOpenExportModal",
            "sumMiniScore-gaze",
            "sumMiniScore-stimming",
            "sumMiniScore-audio",
            "sumMiniScore-balance",
            "cardSumFusion",
            "cardSumStations",
            "cardSumRecords",
            "cardSumVideos",
            "cardSumExaminer",
            "cardSumFlags",
            "badgeSumFusion",
            "badgeSumStations",
            "badgeSumRecords",
            "badgeSumVideos",
            "badgeSumExaminer",
            "badgeSumFlags",
        ):
            assert f'id="{req_id}"' in report_slice, f"Missing {req_id} in #viewReport"

        assert "Save &amp; Print Report" in report_slice
        assert 'data-open-report="export"' in report_slice
        assert 'id="sgReportArcGrad"' in report_slice
        assert 'url(#sgReportArcGrad)' in report_slice
        assert "btnSaveRecords" not in report_slice  # moved cleanly into modal Save & Print panel

        # Native <dialog id="reportDetailModal"> attributes, 7 tabs, and all preserved panel IDs
        assert 'closedby="any"' in modal_slice
        assert 'aria-labelledby="reportDetailTitle"' in modal_slice
        assert '<form method="dialog"' in modal_slice
        for tab_key in ("export", "fusion", "stations", "records", "videos", "examiner", "flags"):
            assert f'data-rtab="{tab_key}"' in modal_slice
            assert f'id="rpanel-{tab_key}"' in modal_slice

        for preserved_id in (
            "reportDetailTitle",
            "btnSaveRecords",
            "btnPrintThermal",
            "btnPrintSummary",
            "btnDlPdf",
            "btnDlExcel",
            "modalExportToast",
            "sumFusionSection",
            "sumFusionFormula",
            "sumRadarBox",
            "sumContribBox",
            "sumStationsGrid",
            "btnRefreshRecords",
            "recordsTbody",
            "btnRefreshVideos",
            "videosDirNote",
            "videosFoldersHost",
            "examinerDetails",
            "examinerContent",
            "sumFlagsBlock",
            "sumFlagsList",
        ):
            assert f'id="{preserved_id}"' in modal_slice, f"Missing {preserved_id} in #reportDetailModal"

        # CSS desktop 100dvh lock + Modern Web Guidance modal dialog containment rules
        code_c, _, body_c = await _asgi_request(app, "GET", "/static/styles.css")
        assert code_c == 200
        css = body_c.decode("utf-8")
        assert "@media (min-width: 980px) and (min-height: 660px)" in css
        assert "height: 100dvh;" in css
        assert "grid-template-columns: 1.14fr 0.86fr;" in css
        assert "dialog.sg-report-modal[open]" in css
        assert "dialog.sg-report-modal:modal" in css
        assert "dialog.sg-report-modal::backdrop" in css

        # JS modal controller & pointerdown/pointerup outside-rect fallback
        code_j, _, body_j = await _asgi_request(app, "GET", "/static/app.js")
        assert code_j == 200
        js = body_j.decode("utf-8")
        assert "openReportDetailModal" in js
        assert "closeReportDetailModal" in js
        assert '"closedBy" in HTMLDialogElement.prototype' in js
        assert 'addEventListener("pointerdown"' in js
        assert 'addEventListener("pointerup"' in js

    asyncio.run(_run())
