"""Starlette + Uvicorn local server for the SenseGuard Apple-style web UI."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.types import Scope
from starlette.websockets import WebSocket, WebSocketDisconnect

from senseguard.config import project_root
from senseguard.web.engine import SenseGuardWebEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _asset_hash(path: Path) -> str:
    """Return a short content hash for cache-busting static CSS/JS URLs across Pi deploys."""
    if not path.is_file():
        return "dev"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


class _NoCacheStaticFiles(StaticFiles):
    """StaticFiles mount that prevents stale browser heuristic caching after deploys."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache, must-revalidate"
        return resp


def create_app(engine: SenseGuardWebEngine | None = None) -> Starlette:
    """Create the SenseGuard Starlette ASGI application."""
    eng = engine or SenseGuardWebEngine()
    index_path = STATIC_DIR / "index.html"
    css_path = STATIC_DIR / "styles.css"
    js_path = STATIC_DIR / "app.js"
    cached_sig: tuple[int, int, int] = (-1, -1, -1)
    cached_html = ""

    def _render_index_html() -> str:
        nonlocal cached_sig, cached_html
        sig = (
            index_path.stat().st_mtime_ns if index_path.is_file() else 0,
            css_path.stat().st_mtime_ns if css_path.is_file() else 0,
            js_path.stat().st_mtime_ns if js_path.is_file() else 0,
        )
        if sig != cached_sig:
            css_ver = _asset_hash(css_path)
            js_ver = _asset_hash(js_path)
            cached_html = (
                index_path.read_text(encoding="utf-8")
                .replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_ver}"')
                .replace('src="/static/app.js"', f'src="/static/app.js?v={js_ver}"')
            )
            cached_sig = sig
        return cached_html

    _render_index_html()

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        eng.start()
        try:
            yield
        finally:
            eng.stop()

    async def index(_request: Request) -> Response:
        return HTMLResponse(
            _render_index_html(),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    async def video_feed(request: Request) -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            last_seq = -1
            while not await request.is_disconnected():
                got = await asyncio.to_thread(eng.get_latest_jpeg, last_seq, 0.35)
                if got is None:
                    await asyncio.sleep(0.05)
                    continue
                last_seq, jpg = got
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    async def ws_video(ws: WebSocket) -> None:
        await ws.accept()
        last_seq = -1
        try:
            while True:
                got = await asyncio.to_thread(eng.get_latest_jpeg, last_seq, 0.35)
                if got is None:
                    await asyncio.sleep(0.02)
                    continue
                last_seq, jpg = got
                await ws.send_bytes(jpg)
                # 1-in-flight browser ack prevents TCP/Wi-Fi frame queue buildup while keeping compatibility
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.25)
                    if msg.get("type") == "websocket.disconnect":
                        return
                except asyncio.TimeoutError:
                    pass
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError, OSError):
            return

    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        last_payload = ""
        try:
            while True:
                payload = json.dumps(eng.get_state(), separators=(",", ":"))
                if payload != last_payload:
                    await ws.send_text(payload)
                    last_payload = payload
                await asyncio.sleep(0.10)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            return

    async def api_state(_request: Request) -> JSONResponse:
        return JSONResponse(eng.get_state())

    async def api_select_step(request: Request) -> JSONResponse:
        step = request.path_params["step"]
        if step not in ("gaze", "stimming", "audio", "balance", "report"):
            return JSONResponse({"error": f"Unknown step: {step}"}, status_code=400)
        return JSONResponse(eng.select_step(step))  # type: ignore[arg-type]

    async def api_session_start(_request: Request) -> JSONResponse:
        return JSONResponse(eng.start_smart_screening())

    async def api_start_station(request: Request) -> JSONResponse:
        station = request.path_params["station"]
        if station not in ("gaze", "stimming", "audio", "balance"):
            return JSONResponse({"error": f"Unknown station: {station}"}, status_code=400)
        force_cal = request.query_params.get("calibrate", "0") in ("1", "true", "yes")
        return JSONResponse(eng.start_station(station, force_calibrate=force_cal))  # type: ignore[arg-type]

    async def api_session_continue(_request: Request) -> JSONResponse:
        return JSONResponse(eng.continue_smart_flow())

    async def api_calib_capture(_request: Request) -> JSONResponse:
        return JSONResponse(eng.capture_calibration_point())

    async def api_skip_calib(_request: Request) -> JSONResponse:
        return JSONResponse(eng.skip_calibration())

    async def api_session_stop(_request: Request) -> JSONResponse:
        return JSONResponse(eng.stop_active())

    async def api_session_reset(_request: Request) -> JSONResponse:
        return JSONResponse(eng.reset_session())

    async def api_session_save(_request: Request) -> JSONResponse:
        try:
            out = await asyncio.to_thread(eng.save_current_session)
            return JSONResponse(out)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_settings(request: Request) -> JSONResponse:
        try:
            payload: dict[str, Any] = await request.json()
            return JSONResponse(eng.update_settings(payload))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_hardware(_request: Request) -> JSONResponse:
        data = await asyncio.to_thread(eng.list_hardware_devices)
        return JSONResponse(data)

    async def api_test_mic(_request: Request) -> JSONResponse:
        try:
            data = await asyncio.to_thread(eng.test_microphone, 1.4)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    async def api_mic_monitor_start(request: Request) -> JSONResponse:
        try:
            body: dict[str, Any] = {}
            raw = await request.body()
            if raw:
                body = json.loads(raw.decode("utf-8"))
            dev = body.get("audio_device_index")
            data = await asyncio.to_thread(eng.start_mic_monitor, dev)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    async def api_mic_monitor_stop(_request: Request) -> JSONResponse:
        data = await asyncio.to_thread(eng.stop_mic_monitor)
        return JSONResponse(data)

    async def api_test_printer(request: Request) -> JSONResponse:
        try:
            body: dict[str, Any] = {}
            raw = await request.body()
            if raw:
                body = json.loads(raw.decode("utf-8"))
            dev = body.get("thermal_printer_device")
            data = await asyncio.to_thread(eng.print_thermal_test, dev)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    async def api_replay_datasets(_request: Request) -> JSONResponse:
        return JSONResponse({"items": eng.list_dataset_samples()})

    async def api_replay_dataset_run(request: Request) -> JSONResponse:
        try:
            sample_id = int(request.path_params["sample_id"])
            state = await asyncio.to_thread(eng.run_dataset_sample, sample_id)
            return JSONResponse(state)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_replay_upload(request: Request) -> JSONResponse:
        try:
            form = await request.form()
            station = str(form.get("station", "")).strip()
            upload = form.get("file")
            onset_raw = form.get("onset_ms")
            onset_ms = float(onset_raw) if onset_raw not in (None, "") else None
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "No file uploaded."}, status_code=400)
            raw_bytes = await upload.read()
            filename = getattr(upload, "filename", "upload.bin") or "upload.bin"
            state = await asyncio.to_thread(
                eng.run_uploaded_replay, station, filename, raw_bytes, onset_ms=onset_ms
            )
            return JSONResponse(state)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_sessions(_request: Request) -> JSONResponse:
        return JSONResponse({"sessions": eng.list_saved_sessions()})

    async def api_sessions_load(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            state = await asyncio.to_thread(eng.load_saved_session, str(body.get("filename", "")))
            return JSONResponse(state)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    async def api_examiner(_request: Request) -> JSONResponse:
        return JSONResponse(eng.get_examiner_proof())

    async def api_figures(request: Request) -> Response:
        safe = Path(request.path_params["filename"]).name
        fig_path = project_root() / "docs" / "figures" / safe
        if not fig_path.is_file() or fig_path.suffix.lower() not in (".png", ".jpg", ".svg"):
            return JSONResponse({"error": "Figure not found."}, status_code=404)
        return FileResponse(fig_path)

    async def api_export_pdf(_request: Request) -> Response:
        try:
            fname, data = await asyncio.to_thread(eng.export_pdf_bytes)
            return Response(
                content=data,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_export_excel(_request: Request) -> Response:
        try:
            fname, data = await asyncio.to_thread(eng.export_excel_bytes)
            return Response(
                content=data,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_export_json(_request: Request) -> Response:
        try:
            fname, data = await asyncio.to_thread(eng.export_json_bytes)
            return Response(
                content=data,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_export_thermal_print(request: Request) -> JSONResponse:
        try:
            body: dict[str, Any] = {}
            raw = await request.body()
            if raw:
                body = json.loads(raw.decode("utf-8"))
            dev = body.get("thermal_printer_device")
            data = await asyncio.to_thread(eng.print_thermal_summary, dev)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    async def api_analytics(_request: Request) -> JSONResponse:
        return JSONResponse(eng.get_session_analytics())

    async def api_print_data(_request: Request) -> JSONResponse:
        gauge_uri = await asyncio.to_thread(eng.render_gauge_data_uri)
        return JSONResponse(
            {
                "state": eng.get_state(),
                "gauge_data_uri": gauge_uri,
                "analytics": eng.get_session_analytics(),
            }
        )

    async def api_videos(_request: Request) -> JSONResponse:
        by_station = await asyncio.to_thread(eng.list_saved_videos_by_station)
        videos = await asyncio.to_thread(eng.list_saved_videos)
        return JSONResponse(
            {
                "recordings_dir": str(eng.recordings_dir),
                "by_station": by_station,
                "videos": videos,
            }
        )

    def _media_file_response(path: Path) -> FileResponse:
        ext = path.suffix.lower()
        if ext == ".mp4":
            mtype = "video/mp4"
        elif ext == ".wav":
            mtype = "audio/wav"
        else:
            mtype = "video/x-msvideo"
        return FileResponse(path, media_type=mtype, filename=path.name)

    async def api_video_station_zip(request: Request) -> Response:
        station = request.path_params["station"]
        try:
            fname, data = await asyncio.to_thread(eng.export_station_zip_bytes, station)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    async def api_video_download_in_folder(request: Request) -> Response:
        try:
            path = eng.resolve_video_path(
                request.path_params["filename"],
                folder=request.path_params["folder"],
            )
        except FileNotFoundError:
            return JSONResponse({"error": "Recorded video not found."}, status_code=404)
        return _media_file_response(path)

    async def api_video_download(request: Request) -> Response:
        try:
            path = eng.resolve_video_path(request.path_params["filename"])
        except FileNotFoundError:
            return JSONResponse({"error": "Recorded video not found."}, status_code=404)
        return _media_file_response(path)

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/video_feed", video_feed, methods=["GET"]),
        WebSocketRoute("/ws", ws_telemetry),
        WebSocketRoute("/ws/video", ws_video),
        Route("/api/state", api_state, methods=["GET"]),
        Route("/api/analytics", api_analytics, methods=["GET"]),
        Route("/api/step/{step}", api_select_step, methods=["POST"]),
        Route("/api/session/start", api_session_start, methods=["POST"]),
        Route("/api/session/station/{station}", api_start_station, methods=["POST"]),
        Route("/api/session/continue", api_session_continue, methods=["POST"]),
        Route("/api/session/calib-capture", api_calib_capture, methods=["POST"]),
        Route("/api/session/skip-calib", api_skip_calib, methods=["POST"]),
        Route("/api/session/stop", api_session_stop, methods=["POST"]),
        Route("/api/session/reset", api_session_reset, methods=["POST"]),
        Route("/api/session/save", api_session_save, methods=["POST"]),
        Route("/api/settings", api_settings, methods=["POST"]),
        Route("/api/hardware", api_hardware, methods=["GET"]),
        Route("/api/hardware/test-mic", api_test_mic, methods=["POST"]),
        Route("/api/hardware/mic-monitor/start", api_mic_monitor_start, methods=["POST"]),
        Route("/api/hardware/mic-monitor/stop", api_mic_monitor_stop, methods=["POST"]),
        Route("/api/hardware/test-printer", api_test_printer, methods=["POST"]),
        Route("/api/replay/datasets", api_replay_datasets, methods=["GET"]),
        Route("/api/replay/dataset/{sample_id:int}", api_replay_dataset_run, methods=["POST"]),
        Route("/api/replay/upload", api_replay_upload, methods=["POST"]),
        Route("/api/sessions", api_sessions, methods=["GET"]),
        Route("/api/sessions/load", api_sessions_load, methods=["POST"]),
        Route("/api/examiner", api_examiner, methods=["GET"]),
        Route("/api/figures/{filename}", api_figures, methods=["GET"]),
        Route("/api/export/pdf", api_export_pdf, methods=["GET"]),
        Route("/api/export/excel", api_export_excel, methods=["GET"]),
        Route("/api/export/json", api_export_json, methods=["GET"]),
        Route("/api/export/thermal-print", api_export_thermal_print, methods=["POST"]),
        Route("/api/export/print-data", api_print_data, methods=["GET"]),
        Route("/api/videos", api_videos, methods=["GET"]),
        Route("/api/videos/zip/{station}", api_video_station_zip, methods=["GET"]),
        Route("/api/videos/{folder}/{filename}", api_video_download_in_folder, methods=["GET"]),
        Route("/api/videos/{filename}", api_video_download, methods=["GET"]),
        Mount("/static", app=_NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]

    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.engine = eng
    return app
