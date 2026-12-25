"""58 mm ESC/POS thermal receipt formatter and safe RFCOMM/USB writer for SenseGuard.

Targets portable 58 mm thermal printers (verified on MPT-II, 32-column Font A) over
Bluetooth RFCOMM (`/dev/rfcomm*`) or USB printer class (`/dev/usb/lp*`) using pure
Python stdlib with zero external dependencies.
"""

from __future__ import annotations

import errno
import os
import stat
import textwrap
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from senseguard.fusion.taxonomy import classify_station_result
from senseguard.schemas import TASK_NAMES, SessionReport, TaskResult

# Standard ESC/POS control sequences (verified on MPT-II 58 mm)
ESC_INIT = b"\x1b@"
ESC_ALIGN_LEFT = b"\x1ba\x00"
ESC_ALIGN_CENTER = b"\x1ba\x01"
ESC_BOLD_ON = b"\x1bE\x01"
ESC_BOLD_OFF = b"\x1bE\x00"
GS_SIZE_NORMAL = b"\x1d!\x00"
GS_SIZE_DOUBLE_H = b"\x1d!\x01"
GS_SIZE_DOUBLE_WH = b"\x1d!\x11"

DEFAULT_COLUMNS = 32
DEFAULT_TRAILING_FEEDS = 5

_STATION_SHORT_LABELS: dict[str, str] = {
    "gaze": "1A Eye Gaze",
    "stimming": "1B Movement",
    "audio": "2  Audio",
    "balance": "3  Balance",
}

_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2014": "-",
    "\u2013": "-",
    "\u2212": "-",
    "\u00b7": "|",
    "\u2022": "*",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u00b0": " deg",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00d7": "x",
    "\u2192": "->",
    "\u2190": "<-",
    "\u00a0": " ",
}


@dataclass(frozen=True, slots=True)
class ThermalReceipt:
    """Rendered ESC/POS byte stream alongside its plain-text 32-column preview."""

    escpos_bytes: bytes
    preview_text: str
    columns: int


def sanitize_ascii(text: str, *, collapse_whitespace: bool = True) -> str:
    """Convert text to clean printable 7-bit ASCII for ESC/POS thermal printers."""
    out = str(text or "")
    for src, dst in _UNICODE_REPLACEMENTS.items():
        out = out.replace(src, dst)
    cleaned = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in out)
    if collapse_whitespace:
        return " ".join(cleaned.split())
    return cleaned.rstrip()


def _wrap(text: str, width: int, *, indent: str = "") -> list[str]:
    clean = sanitize_ascii(text, collapse_whitespace=True)
    if not clean:
        return []
    avail = max(8, width - len(indent))
    lines = textwrap.wrap(
        clean,
        width=avail,
        break_long_words=True,
        break_on_hyphens=True,
    )
    return [f"{indent}{ln}" for ln in lines]


def _center_preview(line: str, width: int) -> str:
    clean = sanitize_ascii(line)
    if len(clean) >= width:
        return clean[:width]
    pad = (width - len(clean)) // 2
    return (" " * pad) + clean


def _ascii_risk_bar(score: float, *, bar_width: int = 18) -> str:
    clamped = max(0.0, min(100.0, float(score)))
    filled = int(round((clamped / 100.0) * bar_width))
    filled = max(0, min(bar_width, filled))
    return f"[{'#' * filled}{'.' * (bar_width - filled)}] {clamped:5.1f}%"


def _short_band(band: str) -> str:
    low = (band or "").strip().lower()
    if low.startswith("low"):
        return "Low"
    if low.startswith("med"):
        return "Med"
    if low.startswith("high"):
        return "High"
    return "N/A"


def _station_detail_text(
    task_name: str,
    res: TaskResult | None,
    *,
    low_max: float,
    medium_max: float,
) -> str:
    if res is None:
        return "Not run"
    if not res.completed or res.risk_score is None:
        reason = sanitize_ascii(res.error_reason or "Incomplete")
        return f"Incomplete ({reason[:20]})" if reason else "Incomplete"

    m = res.metrics or {}
    cls = classify_station_result(task_name, res, low_max=low_max, medium_max=medium_max)
    if task_name == "gaze":
        parts: list[str] = []
        if "social_gaze_ratio" in m and m["social_gaze_ratio"] is not None:
            parts.append(f"On-screen {float(m['social_gaze_ratio']) * 100.0:.0f}%")
        if "aversion_count" in m and m["aversion_count"] is not None:
            av = int(m["aversion_count"])
            parts.append(f"{av} aversion" if av == 1 else f"{av} aversions")
        return ", ".join(parts) if parts else cls.behavior_class

    if task_name == "stimming":
        freq = m.get("dominant_freq_hz")
        if freq is not None and float(freq) > 0.0:
            return f"{cls.behavior_class} ({float(freq):.2f} Hz)"
        ep = int(m.get("episode_count", 0) or 0)
        return f"{cls.behavior_class} ({ep} ep)"

    if task_name == "audio":
        parts = []
        if m.get("cue_count"):
            rc = int(m.get("responded_count", 0) or 0)
            cc = int(m.get("cue_count", 0) or 0)
            parts.append(f"Cues {rc}/{cc}")
        lat = m.get("response_latency_ms")
        if lat is not None:
            parts.append(f"{float(lat):.0f}ms")
        iqr = m.get("f0_iqr_hz")
        if iqr is not None:
            parts.append(f"IQR {float(iqr):.0f}Hz")
        return ", ".join(parts) if parts else cls.behavior_class

    # balance
    dual_tag = " (Dual)" if m.get("dual_camera_active") else ""
    sway = m.get("sway_std_norm")
    steps = int(m.get("step_off_count", 0) or 0)
    if sway is not None:
        return f"Sway {float(sway):.2f}, steps {steps}{dual_tag}"
    return f"{cls.behavior_class}{dual_tag}"


def _next_step_guidance(band: str, completed_count: int) -> str:
    if completed_count <= 0 or band == "Incomplete":
        return "No stations completed. Repeat capture under calm, well-lit conditions."
    if band == "Low Risk":
        base = "Observed signs fell within typical ranges. Continue routine developmental checks."
    elif band == "Medium Risk":
        base = "Moderate behavioral indicators observed. Share the full PDF/Excel report with a pediatrician."
    else:
        base = "Elevated behavioral indicators observed. Formal clinical evaluation by a specialist is recommended."
    if completed_count < len(TASK_NAMES):
        base += f" Note: {completed_count}/4 stations completed."
    return base


class _EscPosBuilder:
    """Builds synchronized ESC/POS byte streams and plain-text previews."""

    def __init__(self, columns: int = DEFAULT_COLUMNS) -> None:
        self.columns = max(24, min(48, int(columns)))
        self._buf = bytearray(ESC_INIT + ESC_ALIGN_LEFT + GS_SIZE_NORMAL + ESC_BOLD_OFF)
        self._preview: list[str] = []

    def rule(self, char: str = "-") -> None:
        line = char[0] * self.columns
        self._buf.extend(ESC_ALIGN_LEFT + GS_SIZE_NORMAL + ESC_BOLD_OFF)
        self._buf.extend(line.encode("ascii") + b"\n")
        self._preview.append(line)

    def left(self, text: str, *, bold: bool = False, indent: str = "") -> None:
        self._buf.extend(ESC_ALIGN_LEFT + GS_SIZE_NORMAL)
        self._buf.extend(ESC_BOLD_ON if bold else ESC_BOLD_OFF)
        for ln in _wrap(text, self.columns, indent=indent):
            self._buf.extend(ln.encode("ascii") + b"\n")
            self._preview.append(ln)
        if bold:
            self._buf.extend(ESC_BOLD_OFF)

    def kv(self, label: str, value: str, *, key_width: int = 7) -> None:
        prefix = f"{sanitize_ascii(label):<{key_width}}: "
        clean_val = sanitize_ascii(value) or "-"
        avail = max(8, self.columns - len(prefix))
        wrapped = textwrap.wrap(
            clean_val,
            width=avail,
            break_long_words=True,
            break_on_hyphens=True,
        ) or ["-"]
        self._buf.extend(ESC_ALIGN_LEFT + GS_SIZE_NORMAL + ESC_BOLD_OFF)
        for i, chunk in enumerate(wrapped):
            ln = f"{prefix if i == 0 else (' ' * len(prefix))}{chunk}"
            self._buf.extend(ln.encode("ascii") + b"\n")
            self._preview.append(ln)

    def raw_left(self, line: str, *, bold: bool = False) -> None:
        clean = sanitize_ascii(line, collapse_whitespace=False)[: self.columns]
        self._buf.extend(ESC_ALIGN_LEFT + GS_SIZE_NORMAL)
        self._buf.extend(ESC_BOLD_ON if bold else ESC_BOLD_OFF)
        self._buf.extend(clean.encode("ascii") + b"\n")
        self._preview.append(clean)
        if bold:
            self._buf.extend(ESC_BOLD_OFF)

    def center(
        self,
        text: str,
        *,
        bold: bool = False,
        double_h: bool = False,
        double_wh: bool = False,
    ) -> None:
        width = self.columns // 2 if double_wh else self.columns
        size_cmd = GS_SIZE_DOUBLE_WH if double_wh else (GS_SIZE_DOUBLE_H if double_h else GS_SIZE_NORMAL)
        self._buf.extend(ESC_ALIGN_CENTER + size_cmd)
        self._buf.extend(ESC_BOLD_ON if bold else ESC_BOLD_OFF)
        for ln in _wrap(text, width):
            self._buf.extend(ln.encode("ascii") + b"\n")
            self._preview.append(_center_preview(ln, self.columns))
        self._buf.extend(ESC_BOLD_OFF + GS_SIZE_NORMAL + ESC_ALIGN_LEFT)

    def feed(self, lines: int = DEFAULT_TRAILING_FEEDS) -> None:
        n = max(1, min(10, int(lines)))
        self._buf.extend(ESC_ALIGN_LEFT + GS_SIZE_NORMAL + ESC_BOLD_OFF)
        self._buf.extend(b"\n" * n)

    def build(self) -> ThermalReceipt:
        return ThermalReceipt(
            escpos_bytes=bytes(self._buf),
            preview_text="\n".join(self._preview),
            columns=self.columns,
        )


def format_thermal_receipt(
    report: SessionReport,
    *,
    low_max: float = 33.0,
    medium_max: float = 66.0,
    columns: int = DEFAULT_COLUMNS,
    trailing_feeds: int = DEFAULT_TRAILING_FEEDS,
) -> ThermalReceipt:
    """Format a SenseGuard SessionReport into a concise 58 mm ESC/POS slip."""
    b = _EscPosBuilder(columns=columns)

    b.rule("=")
    b.center("SENSEGUARD", bold=True, double_wh=True)
    b.center("Early Screening Summary")
    b.rule("=")

    child_name = sanitize_ascii(report.child_id) or "Not specified"
    if report.age_years is not None:
        yr = int(report.age_years)
        age_str = f"{yr} {'year' if yr == 1 else 'years'}"
    else:
        age_str = "Not specified"
    gender_str = sanitize_ascii(report.gender or "") or "Not specified"
    sess_id = sanitize_ascii(report.session_id) or "Pending"
    dt_raw = sanitize_ascii(report.created_at or "")
    date_str = f"{dt_raw[:16].replace('T', ' ')} UTC" if len(dt_raw) >= 16 else (dt_raw or "Pending")

    b.kv("Name", child_name)
    b.kv("Age", age_str)
    b.kv("Gender", gender_str)
    b.kv("Session", sess_id)
    b.kv("Date", date_str)

    b.rule("-")
    b.center("OVERALL FUSED RISK", bold=True)
    if report.overall_risk_score is not None:
        score_val = float(report.overall_risk_score)
        band_upper = sanitize_ascii(report.overall_risk_band).upper()
        b.center(f"{score_val:.1f}%  {band_upper}", bold=True, double_h=True)
        b.center(_ascii_risk_bar(score_val, bar_width=18))
    else:
        b.center("INCOMPLETE", bold=True, double_h=True)
    b.center(f"Stations: {report.completed_count} / {len(TASK_NAMES)}")

    b.rule("-")
    b.raw_left("STATION BREAKDOWN", bold=True)
    for task_name in TASK_NAMES:
        res = report.tasks.get(task_name)
        label = _STATION_SHORT_LABELS[task_name]
        if res is not None and res.completed and res.risk_score is not None:
            cls = classify_station_result(task_name, res, low_max=low_max, medium_max=medium_max)
            score_txt = f"{float(res.risk_score):5.1f}%"
            band_txt = _short_band(cls.risk_band)
            b.raw_left(f"{label:<11} : {score_txt}  {band_txt}")
        else:
            b.raw_left(f"{label:<11} :   N/A  --")
        detail = _station_detail_text(task_name, res, low_max=low_max, medium_max=medium_max)
        b.left(detail, indent="   ")

    if report.summary_flags:
        b.rule("-")
        b.raw_left("NOTICES", bold=True)
        for flag in report.summary_flags[:3]:
            b.left(f"- {flag}")

    b.rule("-")
    b.raw_left("NEXT STEP", bold=True)
    b.left(_next_step_guidance(report.overall_risk_band, report.completed_count))

    b.rule("-")
    b.center("Thank you for choosing", bold=True)
    b.center("SenseGuard!", bold=True)
    b.rule("-")

    b.raw_left("REMINDER", bold=True)
    b.left(
        "SenseGuard is a screening aid only. It does NOT diagnose autism. "
        "Professional clinical consultation is recommended."
    )
    b.rule("=")
    b.feed(trailing_feeds)
    return b.build()


def build_thermal_test_receipt(
    *,
    device_label: str = "MPT-II 58mm",
    columns: int = DEFAULT_COLUMNS,
    trailing_feeds: int = DEFAULT_TRAILING_FEEDS,
) -> ThermalReceipt:
    """Build a short hardware self-check receipt to verify Bluetooth/USB printing."""
    b = _EscPosBuilder(columns=columns)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    b.rule("=")
    b.center("SENSEGUARD", bold=True, double_wh=True)
    b.center("Thermal Printer Test OK", bold=True)
    b.rule("-")
    b.kv("Device", sanitize_ascii(device_label))
    b.kv("Width", f"{b.columns} columns (58 mm)")
    b.kv("Time", now_utc)
    b.raw_left("1234567890" * 3 + "12")
    b.rule("-")
    b.center("Thank you for choosing", bold=True)
    b.center("SenseGuard!", bold=True)
    b.rule("=")
    b.feed(trailing_feeds)
    return b.build()


def _candidate_device_paths() -> list[tuple[str, str, str]]:
    """Return standard Linux thermal printer device nodes in priority order."""
    out: list[tuple[str, str, str]] = []
    for idx in range(4):
        out.append((f"/dev/rfcomm{idx}", "bluetooth_rfcomm", f"Bluetooth RFCOMM (/dev/rfcomm{idx})"))
    for idx in range(4):
        out.append((f"/dev/usb/lp{idx}", "usb_lp", f"USB Thermal Printer (/dev/usb/lp{idx})"))
    return out


def _path_exists_and_writable(path_str: str) -> tuple[bool, bool]:
    p = Path(path_str)
    try:
        exists = p.exists()
    except OSError:
        return False, False
    if not exists:
        return False, False
    try:
        writable = os.access(path_str, os.W_OK)
    except OSError:
        writable = False
    return True, writable


def discover_thermal_printers(preferred_device: str | None = None) -> list[dict[str, Any]]:
    """Discover available Bluetooth RFCOMM and USB thermal printer nodes."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    pref = (preferred_device or "").strip()
    if pref and pref.lower() != "auto":
        exists, writable = _path_exists_and_writable(pref)
        if exists:
            transport = (
                "bluetooth_rfcomm"
                if "rfcomm" in pref.lower()
                else ("usb_lp" if "/usb/lp" in pref.lower() else "custom")
            )
            found.append(
                {
                    "path": pref,
                    "transport": transport,
                    "label": f"Configured Printer ({pref})",
                    "writable": writable,
                }
            )
            seen.add(pref)

    if os.name == "posix":
        for dev_path, transport, label in _candidate_device_paths():
            if dev_path in seen:
                continue
            exists, writable = _path_exists_and_writable(dev_path)
            if exists:
                found.append(
                    {
                        "path": dev_path,
                        "transport": transport,
                        "label": label,
                        "writable": writable,
                    }
                )
                seen.add(dev_path)
    return found


def resolve_thermal_printer(preferred_device: str | None = None) -> str | None:
    """Resolve the active thermal printer path, or None if unavailable."""
    pref = (preferred_device or "").strip()
    if pref and pref.lower() != "auto":
        exists, _writable = _path_exists_and_writable(pref)
        return pref if exists else None
    printers = discover_thermal_printers(None)
    for item in printers:
        if item.get("writable"):
            return str(item["path"])
    return str(printers[0]["path"]) if printers else None


def _friendly_printer_error(device_path: str, exc: BaseException) -> str:
    if isinstance(exc, PermissionError):
        return f"Permission denied writing to {device_path}. Add user to 'dialout' or 'lp' group."
    if isinstance(exc, FileNotFoundError):
        return (
            f"Thermal printer device '{device_path}' not found. "
            "Power on the MPT-II and ensure Bluetooth RFCOMM (/dev/rfcomm0) is bound."
        )
    if isinstance(exc, OSError):
        code = getattr(exc, "errno", None)
        if code in (errno.EHOSTDOWN, errno.EHOSTUNREACH, errno.ENOTCONN, errno.ETIMEDOUT, errno.ECONNREFUSED):
            return (
                f"MPT-II printer on {device_path} is unreachable (powered off, low battery, or out of Bluetooth range). "
                "Power it ON and retry."
            )
    return f"Thermal print failed on {device_path}: {exc}"


def send_escpos_bytes(
    device_path: str | Path,
    payload: bytes,
    *,
    timeout_s: float = 10.0,
    drain_wait_s: float = 0.5,
) -> int:
    """Write raw ESC/POS bytes to a thermal printer device with a hard timeout."""
    target = str(device_path).strip()
    if not target:
        raise FileNotFoundError("No thermal printer device configured or detected.")
    if not Path(target).exists():
        raise FileNotFoundError(_friendly_printer_error(target, FileNotFoundError(target)))

    err_box: list[BaseException] = []
    written_box: list[int] = [0]

    def _worker() -> None:
        fd: int | None = None
        try:
            flags = os.O_WRONLY
            if hasattr(os, "O_NOCTTY"):
                flags |= os.O_NOCTTY
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(target, flags)
            st = os.fstat(fd)
            is_char_dev = stat.S_ISCHR(st.st_mode)

            view = memoryview(payload)
            total = 0
            while total < len(view):
                n = os.write(fd, view[total:])
                if n <= 0:
                    raise OSError("Short write to thermal printer device.")
                total += n
            written_box[0] = total

            # Allow Bluetooth RFCOMM / USB printer kernel buffer to drain before closing link
            if is_char_dev and drain_wait_s > 0.0:
                time.sleep(drain_wait_s)
        except BaseException as exc:  # pragma: no cover - mapped below
            err_box.append(exc)
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    th = threading.Thread(target=_worker, daemon=True, name="senseguard-thermal-write")
    th.start()
    th.join(timeout=max(1.0, float(timeout_s)))
    if th.is_alive():
        raise TimeoutError(
            f"Timed out after {timeout_s:.0f}s sending receipt to {target}. "
            "Check that the MPT-II is powered ON and charged."
        )
    if err_box:
        exc = err_box[0]
        if isinstance(exc, FileNotFoundError):
            raise FileNotFoundError(_friendly_printer_error(target, exc)) from exc
        if isinstance(exc, PermissionError):
            raise PermissionError(_friendly_printer_error(target, exc)) from exc
        raise RuntimeError(_friendly_printer_error(target, exc)) from exc
    return written_box[0]
