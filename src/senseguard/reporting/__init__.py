"""Printable clinical-aid, gauge, and Excel report exporters for SenseGuard."""

from senseguard.reporting.excel_export import (
    DEFAULT_EXCEL_FILENAME,
    render_session_excel_bytes,
    upsert_session_to_excel,
)
from senseguard.reporting.gauge import render_risk_gauge_png
from senseguard.reporting.pdf_export import render_session_pdf_bytes
from senseguard.reporting.speedometer import (
    render_animated_speedometer_html,
    score_to_angle_deg,
)
from senseguard.reporting.thermal_printer import (
    ThermalReceipt,
    build_thermal_test_receipt,
    discover_thermal_printers,
    format_thermal_receipt,
    resolve_thermal_printer,
    send_escpos_bytes,
)

__all__ = [
    "DEFAULT_EXCEL_FILENAME",
    "ThermalReceipt",
    "build_thermal_test_receipt",
    "discover_thermal_printers",
    "format_thermal_receipt",
    "render_animated_speedometer_html",
    "render_risk_gauge_png",
    "render_session_excel_bytes",
    "render_session_pdf_bytes",
    "resolve_thermal_printer",
    "score_to_angle_deg",
    "send_escpos_bytes",
    "upsert_session_to_excel",
]
