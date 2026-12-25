"""Non-blocking background MP4/WAV recording organized into per-station subfolders.

Recordings are saved under ``~/Documents/SenseGuard_Recordings/`` inside dedicated
station folders:
- ``1A_Eye_Gaze/``
- ``1B_Movement/``
- ``2_Child_Audio/``
- ``3_Balance_Beam/``

Any legacy flat files directly inside ``SenseGuard_Recordings/`` are migrated
non-destructively into their matching station folder on discovery.
"""

from __future__ import annotations

import io
import os
import queue
import re
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

STATION_ORDER: tuple[str, ...] = ("gaze", "stimming", "audio", "balance")

STATION_FOLDER_NAMES: dict[str, str] = {
    "gaze": "1A_Eye_Gaze",
    "stimming": "1B_Movement",
    "audio": "2_Child_Audio",
    "balance": "3_Balance_Beam",
}

STATION_DISPLAY_LABELS: dict[str, str] = {
    "gaze": "1A. Eye Gaze",
    "stimming": "1B. Movement",
    "audio": "2. Child Audio",
    "balance": "3. Balance Beam",
}

FOLDER_TO_STATION: dict[str, str] = {folder: st for st, folder in STATION_FOLDER_NAMES.items()}

ALLOWED_MEDIA_EXTS: tuple[str, ...] = (".mp4", ".avi", ".wav")

_STATION_SUFFIX_RE = re.compile(r"_(gaze|stimming|audio|balance)(?:_\d+)?$", re.IGNORECASE)


def default_recordings_dir() -> Path:
    """Return the host Documents recordings root (e.g. /home/rasbpi/Documents/SenseGuard_Recordings)."""
    override = os.environ.get("SENSEGUARD_RECORDINGS_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / "Documents" / "SenseGuard_Recordings"


def _sanitize_token(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw).strip()).strip("_-")
    return cleaned[:36] if cleaned else fallback


def station_folder_name(station: str) -> str:
    """Return canonical folder name for a screening station."""
    key = str(station or "").strip().lower()
    if key in STATION_FOLDER_NAMES:
        return STATION_FOLDER_NAMES[key]
    if str(station or "").strip() in FOLDER_TO_STATION:
        return str(station).strip()
    return _sanitize_token(station, "other")


def station_recordings_dir(output_dir: Path | None, station: str) -> Path:
    """Return the station-specific recordings subfolder under the recordings root."""
    base = output_dir or default_recordings_dir()
    return base / station_folder_name(station)


def infer_station_from_filename(filename: str) -> str | None:
    """Infer canonical station key from a SenseGuard recording filename."""
    p = Path(filename)
    m = _STATION_SUFFIX_RE.search(p.stem)
    if m:
        return m.group(1).lower()
    if p.suffix.lower() == ".wav":
        return "audio"
    return None


def _unique_output_path(output_dir: Path, stem: str, ext: str = ".mp4") -> Path:
    candidate = output_dir / f"{stem}{ext}"
    idx = 2
    while candidate.exists():
        candidate = output_dir / f"{stem}_{idx}{ext}"
        idx += 1
    return candidate


def migrate_flat_recordings(output_dir: Path | None = None) -> int:
    """Move legacy flat recordings in root SenseGuard_Recordings into station subfolders."""
    rec_dir = output_dir or default_recordings_dir()
    if not rec_dir.is_dir():
        return 0
    moved = 0
    for entry in list(rec_dir.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in ALLOWED_MEDIA_EXTS:
            continue
        try:
            if entry.stat().st_size <= 0:
                continue
        except OSError:
            continue
        station = infer_station_from_filename(entry.name)
        if station not in STATION_FOLDER_NAMES:
            continue
        dest_dir = rec_dir / STATION_FOLDER_NAMES[station]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = _unique_output_path(dest_dir, entry.stem, entry.suffix)
        try:
            shutil.move(str(entry), str(dest))
            moved += 1
        except OSError:
            continue
    return moved


class AsyncVideoRecorder:
    """Thread-safe, wall-clock-paced background video writer that never stalls live inference."""

    def __init__(
        self,
        output_dir: Path | None = None,
        *,
        child_id: str = "CHILD-001",
        station: str = "gaze",
        target_fps: float = 15.0,
    ) -> None:
        self.base_dir: Path = output_dir or default_recordings_dir()
        self.station: str = str(station or "gaze").strip().lower()
        self.output_dir: Path = station_recordings_dir(self.base_dir, self.station)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_fps: float = max(5.0, min(30.0, float(target_fps)))

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_child = _sanitize_token(child_id, "CHILD")
        safe_station = _sanitize_token(self.station, "station")
        self._stem = f"{stamp}_{safe_child}_{safe_station}"
        self.output_path: Path = _unique_output_path(self.output_dir, self._stem, ".mp4")

        self._queue: queue.Queue[tuple[float, np.ndarray] | None] = queue.Queue(maxsize=48)
        self._lock = threading.Lock()
        self._closed: bool = False
        self._started: bool = False
        self._frames_written: int = 0
        self._error: str | None = None
        self._thread = threading.Thread(target=self._writer_loop, name="SenseGuardVideoWriter", daemon=True)

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> None:
        with self._lock:
            if self._started or self._closed:
                return
            self._started = True
        self._thread.start()

    def write_frame(self, frame_bgr: np.ndarray) -> None:
        """Enqueue a copy of frame_bgr without blocking the camera/AI loop."""
        with self._lock:
            if self._closed:
                return
            if not self._started:
                self._started = True
                self._thread.start()
        try:
            self._queue.put_nowait((time.monotonic(), frame_bgr.copy()))
        except queue.Full:
            # Never block live tracking if SD card write briefly stalls
            pass

    def _open_writer(self, width: int, height: int) -> cv2.VideoWriter | None:
        fourcc_mp4 = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.output_path), fourcc_mp4, self.target_fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
        # Safe fallback to MJPG AVI if system OpenCV lacks mp4v encoder
        self.output_path = _unique_output_path(self.output_dir, self._stem, ".avi")
        fourcc_avi = cv2.VideoWriter_fourcc(*"MJPG")
        writer_avi = cv2.VideoWriter(str(self.output_path), fourcc_avi, self.target_fps, (width, height))
        if writer_avi.isOpened():
            return writer_avi
        writer_avi.release()
        return None

    def _writer_loop(self) -> None:
        writer: cv2.VideoWriter | None = None
        frame_w, frame_h = 0, 0
        t_start: float | None = None
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                ts, frame_bgr = item
                if frame_bgr is None or frame_bgr.size == 0:
                    continue

                fh, fw = frame_bgr.shape[:2]
                if writer is None:
                    writer = self._open_writer(fw, fh)
                    if writer is None:
                        self._error = f"Unable to open VideoWriter for {self.output_path.name}"
                        continue
                    frame_w, frame_h = fw, fh
                    t_start = ts

                if fw != frame_w or fh != frame_h:
                    frame_bgr = cv2.resize(frame_bgr, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)

                elapsed_s = max(0.0, ts - (t_start or ts))
                expected_total = int(round(elapsed_s * self.target_fps)) + 1

                # Drop excess frames on fast 30 fps cameras; duplicate on 10 fps Pi so playback is exact 1.0x
                if self._frames_written > 0 and expected_total <= self._frames_written:
                    continue

                reps = max(1, min(6, expected_total - self._frames_written))
                for _ in range(reps):
                    writer.write(frame_bgr)
                    self._frames_written += 1
        except Exception as exc:
            self._error = str(exc)
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass

    def stop(self) -> Path | None:
        """Flush queued frames, close the MP4 cleanly, and return the saved Path (or None if empty)."""
        with self._lock:
            if self._closed:
                return self.output_path if (self._frames_written > 0 and self.output_path.is_file()) else None
            self._closed = True
            was_started = self._started

        if was_started:
            while True:
                try:
                    self._queue.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break
            if self._thread.is_alive():
                self._thread.join(timeout=4.0)

        if self._frames_written > 0 and self.output_path.is_file() and self.output_path.stat().st_size > 0:
            return self.output_path

        # Remove empty/unwritten stub file if no frames arrived
        if self.output_path.is_file():
            try:
                self.output_path.unlink()
            except OSError:
                pass
        return None


def make_recording_output_path(
    output_dir: Path | None,
    *,
    child_id: str = "CHILD-001",
    station: str = "audio",
    ext: str = ".wav",
) -> Path:
    """Create a unique sanitized recording file path inside its station subfolder."""
    rec_dir = station_recordings_dir(output_dir, station)
    rec_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_child = _sanitize_token(child_id, "CHILD")
    safe_station = _sanitize_token(station, "station")
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    return _unique_output_path(rec_dir, f"{stamp}_{safe_child}_{safe_station}", clean_ext)


def _recording_row(p: Path, *, station: str, folder: str) -> dict[str, Any]:
    st = p.stat()
    ext = p.suffix.lower()
    rel_path = f"{folder}/{p.name}" if folder else p.name
    url = f"/api/videos/{folder}/{p.name}" if folder else f"/api/videos/{p.name}"
    return {
        "filename": p.name,
        "station": station,
        "station_label": STATION_DISPLAY_LABELS.get(station, station),
        "folder": folder,
        "rel_path": rel_path,
        "kind": "audio" if ext == ".wav" else "video",
        "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
        "modified_at": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "path": str(p),
        "url": url,
    }


def _iter_station_media_files(folder_dir: Path) -> list[Path]:
    if not folder_dir.is_dir():
        return []
    files: list[Path] = []
    for p in folder_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in ALLOWED_MEDIA_EXTS:
            continue
        try:
            if p.stat().st_size > 0:
                files.append(p)
        except OSError:
            continue
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def list_recorded_videos_by_station(
    output_dir: Path | None = None,
    *,
    limit_per_station: int = 40,
) -> list[dict[str, Any]]:
    """Return recordings grouped cleanly into the 4 canonical station folders."""
    rec_dir = output_dir or default_recordings_dir()
    migrate_flat_recordings(rec_dir)

    groups: list[dict[str, Any]] = []
    cap = max(1, int(limit_per_station))
    for station in STATION_ORDER:
        folder = STATION_FOLDER_NAMES[station]
        station_dir = rec_dir / folder
        files = _iter_station_media_files(station_dir)
        total_bytes = sum(p.stat().st_size for p in files)
        rows = [_recording_row(p, station=station, folder=folder) for p in files[:cap]]
        groups.append(
            {
                "station": station,
                "label": STATION_DISPLAY_LABELS[station],
                "folder": folder,
                "dir_path": str(station_dir),
                "count": len(files),
                "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
                "zip_url": f"/api/videos/zip/{station}",
                "files": rows,
            }
        )
    return groups


def list_recorded_videos(output_dir: Path | None = None, limit: int = 40) -> list[dict[str, Any]]:
    """List saved screening video & audio recordings newest-first across station subfolders."""
    rec_dir = output_dir or default_recordings_dir()
    if not rec_dir.is_dir():
        return []
    migrate_flat_recordings(rec_dir)

    entries: list[tuple[float, dict[str, Any]]] = []
    for station in STATION_ORDER:
        folder = STATION_FOLDER_NAMES[station]
        for p in _iter_station_media_files(rec_dir / folder):
            entries.append((p.stat().st_mtime, _recording_row(p, station=station, folder=folder)))

    # Keep any unrecognized root-level files visible without breaking legacy scans
    for p in _iter_station_media_files(rec_dir):
        st_key = infer_station_from_filename(p.name) or "other"
        entries.append((p.stat().st_mtime, _recording_row(p, station=st_key, folder="")))

    entries.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in entries[: max(1, int(limit))]]


def resolve_recording_path(
    base_dir: Path,
    filename: str,
    *,
    folder: str | None = None,
) -> Path:
    """Safely resolve a recording inside its station folder (with legacy bare-filename fallback)."""
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() not in ALLOWED_MEDIA_EXTS:
        raise FileNotFoundError(f"Invalid recording filename: {filename}")

    root_resolved = base_dir.resolve()

    if folder is not None:
        safe_folder = Path(folder).name
        if safe_folder != folder or safe_folder not in FOLDER_TO_STATION:
            raise FileNotFoundError(f"Invalid recording folder: {folder}")
        folder_resolved = (root_resolved / safe_folder).resolve()
        target = (folder_resolved / safe_name).resolve()
        if target.parent != folder_resolved or folder_resolved.parent != root_resolved or not target.is_file():
            raise FileNotFoundError(f"Recorded media not found: {safe_folder}/{safe_name}")
        return target

    # Legacy bare filename lookup: prefer inferred station folder, then remaining station folders, then root
    candidates: list[Path] = []
    inferred = infer_station_from_filename(safe_name)
    if inferred in STATION_FOLDER_NAMES:
        candidates.append(root_resolved / STATION_FOLDER_NAMES[inferred])
    for station in STATION_ORDER:
        sub = root_resolved / STATION_FOLDER_NAMES[station]
        if sub not in candidates:
            candidates.append(sub)
    candidates.append(root_resolved)

    for parent in candidates:
        parent_resolved = parent.resolve()
        target = (parent_resolved / safe_name).resolve()
        inside_root = parent_resolved == root_resolved or parent_resolved.parent == root_resolved
        if inside_root and target.parent == parent_resolved and target.is_file():
            return target
    raise FileNotFoundError(f"Recorded media not found: {safe_name}")


def build_station_zip_bytes(base_dir: Path, station: str) -> tuple[str, bytes]:
    """Package all recordings inside one station subfolder into a downloadable ZIP archive."""
    key = str(station or "").strip()
    if key.lower() in STATION_FOLDER_NAMES:
        folder = STATION_FOLDER_NAMES[key.lower()]
    elif key in FOLDER_TO_STATION:
        folder = key
    else:
        raise FileNotFoundError(f"Unknown station folder: {station}")

    migrate_flat_recordings(base_dir)
    station_dir = base_dir / folder
    files = _iter_station_media_files(station_dir)
    if not files:
        raise FileNotFoundError(f"No saved recordings in {folder}.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        for p in files:
            # MP4/AVI are already compressed; store directly to avoid wasting Pi CPU
            comp = zipfile.ZIP_DEFLATED if p.suffix.lower() == ".wav" else zipfile.ZIP_STORED
            zf.write(p, arcname=f"{folder}/{p.name}", compress_type=comp)
    return f"{folder}.zip", buf.getvalue()
