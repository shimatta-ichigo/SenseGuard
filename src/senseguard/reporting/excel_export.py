"""Excel (.xlsx) session data recorder with 3 structured sheets and citation audit trail."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

from senseguard.fusion.taxonomy import STATION_CITATIONS, classify_station_result
from senseguard.schemas import TASK_NAMES, SessionReport

DEFAULT_EXCEL_FILENAME = "senseguard_records.xlsx"

SUMMARY_HEADERS = [
    "Created_UTC",
    "Session_ID",
    "Child_ID",
    "Age_Years",
    "Gender",
    "Source_Mode",
    "Completed_Stations",
    "Overall_Risk_Pct",
    "Overall_Risk_Band",
    "Gaze_Risk_Pct",
    "Gaze_OnScreen_Pct",
    "Gaze_Band",
    "Gaze_Behavior_Class",
    "Gaze_Calibrated",
    "Gaze_Degree_Verified",
    "Stimming_Risk_Pct",
    "Stimming_Active_Pct",
    "Stimming_Band",
    "Stimming_Behavior_Class",
    "Audio_Risk_Pct",
    "Audio_Response_Pct",
    "Audio_Band",
    "Audio_Behavior_Class",
    "Balance_Risk_Pct",
    "Balance_Stability_Pct",
    "Balance_Band",
    "Balance_Behavior_Class",
    "Summary_Flags",
]

TELEMETRY_HEADERS = [
    "Created_UTC",
    "Session_ID",
    "Child_ID",
    "Station",
    "Completed",
    "Risk_Pct",
    "Risk_Band",
    "Behavior_Class",
    "Primary_Metric_Label",
    "Primary_Metric_Pct",
    "Applied_Weight",
    "Confidence",
    "Duration_s",
    "Calibrated_ASD_Prob",
    "Key_Metrics",
    "Citation_Basis",
]

CITATION_HEADERS = [
    "Domain",
    "Multi_Class_Taxonomy_and_Thresholds",
    "Verified_Literature_Citations",
]

HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="000000")
BODY_FONT = Font(name="Calibri", size=10, bold=False, color="111111")
THIN_BORDER = Border(
    top=Side(style="thin", color="000000"),
    bottom=Side(style="medium", color="000000"),
)
ROW_BORDER = Border(bottom=Side(style="hair", color="D9D9D9"))


def _style_header_row(ws: Any, headers: list[str]) -> None:
    existing_headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)] if ws.max_row >= 1 else []
    if ws.max_row == 0:
        ws.append(headers)
    elif existing_headers != headers:
        migrated_rows: list[list[Any]] = []
        for r in range(2, ws.max_row + 1):
            row_map = {
                existing_headers[c - 1]: ws.cell(r, c).value
                for c in range(1, len(existing_headers) + 1)
                if existing_headers[c - 1] is not None
            }
            migrated_rows.append([row_map.get(h) for h in headers])
        ws.delete_rows(1, ws.max_row)
        ws.append(headers)
        for row in migrated_rows:
            ws.append(row)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(1, col_idx)
        cell.font = HEADER_FONT
        cell.border = THIN_BORDER
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"


def _autofit_columns(ws: Any, max_width: int = 44) -> None:
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        best = 10
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row_idx, col_idx).value
            if val is None:
                continue
            line_len = max((len(part) for part in str(val).splitlines()), default=0)
            best = max(best, min(max_width, line_len + 3))
        ws.column_dimensions[col_letter].width = best


def _extract_cal_prob(task_name: str, metrics: dict[str, Any]) -> float | None:
    key_map = {
        "gaze": "figshare_asd_prob",
        "stimming": "stimming_calibrator_prob",
        "audio": "avsrt_asd_prob",
        "balance": "dryad_gait_asd_prob",
    }
    val = metrics.get(key_map.get(task_name, ""))
    return round(float(val), 4) if isinstance(val, (int, float)) else None


def _compact_metrics_str(metrics: dict[str, Any]) -> str:
    parts = [f"{k}={v}" for k, v in metrics.items() if k not in ("gaze_calibrator", "rt_calibrator", "balance_calibrator")]
    return "; ".join(parts[:10])


def _build_summary_row(report: SessionReport, low_max: float, medium_max: float) -> list[Any]:
    cls_map = {
        t: classify_station_result(t, report.tasks.get(t), low_max=low_max, medium_max=medium_max)
        for t in TASK_NAMES
    }
    gaze_res = report.tasks.get("gaze")
    gaze_m = gaze_res.metrics if gaze_res is not None else {}

    def _risk_val(t: str) -> float | None:
        r = report.tasks.get(t)
        return round(float(r.risk_score), 2) if (r and r.completed and r.risk_score is not None) else None

    return [
        report.created_at[:19].replace("T", " "),
        report.session_id,
        report.child_id,
        report.age_years,
        report.gender or "",
        report.source_mode,
        f"{report.completed_count}/{len(TASK_NAMES)}",
        round(float(report.overall_risk_score), 2) if report.overall_risk_score is not None else None,
        report.overall_risk_band,
        _risk_val("gaze"),
        cls_map["gaze"].primary_pct_value,
        cls_map["gaze"].risk_band,
        cls_map["gaze"].behavior_class,
        bool(gaze_m.get("calibrated", False)) if gaze_res and gaze_res.completed else None,
        bool(gaze_m.get("degree_verified", False)) if gaze_res and gaze_res.completed else None,
        _risk_val("stimming"),
        cls_map["stimming"].primary_pct_value,
        cls_map["stimming"].risk_band,
        cls_map["stimming"].behavior_class,
        _risk_val("audio"),
        cls_map["audio"].primary_pct_value,
        cls_map["audio"].risk_band,
        cls_map["audio"].behavior_class,
        _risk_val("balance"),
        cls_map["balance"].primary_pct_value,
        cls_map["balance"].risk_band,
        cls_map["balance"].behavior_class,
        " | ".join(report.summary_flags) if report.summary_flags else "None",
    ]


def _build_telemetry_rows(report: SessionReport, low_max: float, medium_max: float) -> list[list[Any]]:
    rows: list[list[Any]] = []
    stamp = report.created_at[:19].replace("T", " ")
    for t in TASK_NAMES:
        res = report.tasks.get(t)
        cls = classify_station_result(t, res, low_max=low_max, medium_max=medium_max)
        rows.append(
            [
                stamp,
                report.session_id,
                report.child_id,
                t,
                bool(res.completed) if res is not None else False,
                round(float(res.risk_score), 2) if (res and res.completed and res.risk_score is not None) else None,
                cls.risk_band,
                cls.behavior_class,
                cls.primary_pct_label,
                cls.primary_pct_value,
                round(float(report.weights_used.get(t, 0.0)), 4),
                round(float(res.confidence), 3) if res is not None else 0.0,
                round(float(res.duration_s), 2) if res is not None else 0.0,
                _extract_cal_prob(t, res.metrics) if (res and res.completed) else None,
                _compact_metrics_str(res.metrics) if res is not None else "Not executed",
                cls.citation_short,
            ]
        )
    return rows


def _populate_citations_sheet(ws: Any) -> None:
    ws.delete_rows(1, ws.max_row)
    _style_header_row(ws, CITATION_HEADERS)
    domain_labels = [
        ("gaze", "Station 1A: Eye Gaze Tracking"),
        ("stimming", "Station 1B: Repetitive Motion (Stimming)"),
        ("audio", "Station 2: Auditory Response & Vocal Prosody"),
        ("balance", "Station 3: Postural Balance & Gait"),
        ("fusion", "Decision-Level Fusion & Calibration Scope"),
    ]
    for key, label in domain_labels:
        cit = STATION_CITATIONS[key]
        ws.append([label, cit["classes"], cit["full"]])
        row_idx = ws.max_row
        for c in range(1, 4):
            cell = ws.cell(row_idx, c)
            cell.font = BODY_FONT
            cell.border = ROW_BORDER
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 56
    ws.column_dimensions["C"].width = 72


def _upsert_into_workbook(wb: Workbook, report: SessionReport, low_max: float, medium_max: float) -> None:
    ws_sum = wb["Sessions_Summary"] if "Sessions_Summary" in wb.sheetnames else wb.active
    ws_sum.title = "Sessions_Summary"
    _style_header_row(ws_sum, SUMMARY_HEADERS)

    # Upsert summary row by Session_ID (col 2)
    sum_row = _build_summary_row(report, low_max=low_max, medium_max=medium_max)
    target_row_idx: int | None = None
    for r in range(2, ws_sum.max_row + 1):
        if ws_sum.cell(r, 2).value == report.session_id:
            target_row_idx = r
            break
    if target_row_idx is None:
        ws_sum.append(sum_row)
        target_row_idx = ws_sum.max_row
    else:
        for col_idx, val in enumerate(sum_row, start=1):
            ws_sum.cell(target_row_idx, col_idx).value = val

    for col_idx in range(1, len(SUMMARY_HEADERS) + 1):
        cell = ws_sum.cell(target_row_idx, col_idx)
        cell.font = BODY_FONT
        cell.border = ROW_BORDER
        cell.alignment = Alignment(horizontal="left", vertical="center")
    _autofit_columns(ws_sum)

    # Upsert telemetry rows by Session_ID (col 2)
    ws_tel = wb["Station_Telemetry"] if "Station_Telemetry" in wb.sheetnames else wb.create_sheet("Station_Telemetry")
    _style_header_row(ws_tel, TELEMETRY_HEADERS)
    rows_to_delete = [r for r in range(2, ws_tel.max_row + 1) if ws_tel.cell(r, 2).value == report.session_id]
    for r in reversed(rows_to_delete):
        ws_tel.delete_rows(r, 1)

    for trow in _build_telemetry_rows(report, low_max=low_max, medium_max=medium_max):
        ws_tel.append(trow)
        r_idx = ws_tel.max_row
        for col_idx in range(1, len(TELEMETRY_HEADERS) + 1):
            cell = ws_tel.cell(r_idx, col_idx)
            cell.font = BODY_FONT
            cell.border = ROW_BORDER
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    _autofit_columns(ws_tel)

    ws_cit = (
        wb["Citations_Methodology"]
        if "Citations_Methodology" in wb.sheetnames
        else wb.create_sheet("Citations_Methodology")
    )
    _populate_citations_sheet(ws_cit)


def upsert_session_to_excel(
    report: SessionReport,
    excel_path: str | Path,
    *,
    low_max: float = 33.0,
    medium_max: float = 66.0,
) -> Path:
    """Create or update a 3-sheet Excel (.xlsx) workbook with one row per Session_ID."""
    path = Path(excel_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = load_workbook(path) if path.is_file() else Workbook()
    _upsert_into_workbook(wb, report, low_max=low_max, medium_max=medium_max)
    wb.save(path)
    return path


def render_session_excel_bytes(
    report: SessionReport,
    *,
    existing_excel_path: str | Path | None = None,
    low_max: float = 33.0,
    medium_max: float = 66.0,
) -> bytes:
    """Return in-memory .xlsx bytes containing cumulative history (if present) plus current report."""
    path = Path(existing_excel_path) if existing_excel_path else None
    wb = load_workbook(path) if (path is not None and path.is_file()) else Workbook()
    _upsert_into_workbook(wb, report, low_max=low_max, medium_max=medium_max)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
