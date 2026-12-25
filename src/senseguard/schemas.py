"""Typed data contracts for SenseGuard tasks, calibration, and reports."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASK_NAMES = ("gaze", "stimming", "audio", "balance")
TARGET_AGE_MIN_YEARS = 2
TARGET_AGE_MAX_YEARS = 6
ALLOWED_GENDERS = ("Male", "Female", "Other", "Prefer not to say")


def normalize_gender(value: str | None) -> str | None:
    """Normalize child gender metadata into a clean canonical label."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    mapping = {
        "male": "Male",
        "m": "Male",
        "boy": "Male",
        "female": "Female",
        "f": "Female",
        "girl": "Female",
        "other": "Other",
        "others": "Other",
        "prefer not to say": "Prefer not to say",
        "prefer_not_to_say": "Prefer not to say",
        "unspecified": "Prefer not to say",
    }
    return mapping.get(lower, cleaned[:32])

DEFAULT_DISCLAIMER = (
    "SenseGuard is a non-invasive behavioral screening aid only. It does NOT "
    "diagnose Autism Spectrum Disorder (ASD) and does not replace clinical "
    "evaluation by qualified healthcare professionals."
)


def sanitize_session_name(name: str) -> str:
    """Normalize a user-provided or auto-generated report filename stem."""
    cleaned = name.strip()
    if cleaned.lower().endswith(".json"):
        cleaned = cleaned[:-5]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "session"


def risk_band_for_score(
    score: float | None,
    low_max: float = 33.0,
    medium_max: float = 66.0,
) -> str:
    """Map a 0-100 risk score to Low, Medium, or High Risk."""
    if score is None:
        return "Incomplete"
    if score <= low_max:
        return "Low Risk"
    if score <= medium_max:
        return "Medium Risk"
    return "High Risk"


@dataclass(slots=True)
class CalibrationProfile:
    """3-point or 5-point 2D screen and head-angle calibration parameters for webcam gaze tracking."""

    center_iris_x: float = 0.50
    center_iris_y: float = 0.50
    left_iris_x: float = 0.35
    right_iris_x: float = 0.65
    up_iris_y: float = 0.38
    down_iris_y: float = 0.62
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    calibrated: bool = False
    target_yaw_deg: float = 15.0
    left_yaw_deg: float = -15.0
    right_yaw_deg: float = 15.0
    target_pitch_deg: float = 10.0
    up_pitch_deg: float = -10.0
    down_pitch_deg: float = 10.0
    degree_verified: bool = False
    vertical_verified: bool = False
    calib_points: int = 3
    calibration_rms_deg: float | None = None
    affine_x_weights: tuple[float, ...] | None = None
    affine_y_weights: tuple[float, ...] | None = None
    affine_err_x_pct: float | None = None
    affine_err_y_pct: float | None = None
    affine_reproj_err_pct: float | None = None

    @property
    def has_affine_x(self) -> bool:
        """Return True when the decoupled 3-parameter horizontal screen mapping is fitted."""
        return self.affine_x_weights is not None and len(self.affine_x_weights) == 3

    @property
    def has_affine_y(self) -> bool:
        """Return True when the decoupled 3-parameter vertical screen mapping is fitted."""
        return self.affine_y_weights is not None and len(self.affine_y_weights) == 3

    @property
    def has_affine_model(self) -> bool:
        """Return True when at least the decoupled horizontal affine screen mapping is fitted."""
        return self.has_affine_x

    def predict_screen_xy(
        self,
        iris_x: float,
        iris_y: float,
        yaw_deg: float,
        pitch_deg: float,
    ) -> tuple[float, float] | None:
        """Predict normalized screen coordinates (sx, sy) via decoupled X/Y affine models.

        Uses MediaPipe OpenGL sign convention (+Y=up, so -rel_pitch aligns with screen +Y=down).
        """
        if not self.has_affine_x or self.affine_x_weights is None:
            return None
        d_ix = (float(iris_x) - float(self.center_iris_x)) / 0.12
        d_yaw = (float(yaw_deg) - float(self.yaw_offset_deg)) / 15.0
        wx0, wx1, wx2 = self.affine_x_weights
        sx = wx0 + wx1 * d_ix + wx2 * d_yaw

        rel_pitch = float(pitch_deg) - float(self.pitch_offset_deg)
        d_iy = (float(iris_y) - float(self.center_iris_y)) / 0.10
        if self.has_affine_y and self.affine_y_weights is not None:
            d_pitch_down = -rel_pitch / 10.0
            wy0, wy1, wy2 = self.affine_y_weights
            sy = wy0 + wy1 * d_iy + wy2 * d_pitch_down
        else:
            sy = 0.5 + 0.5 * (0.55 * d_iy + 0.45 * (-rel_pitch / 16.0))
        return (float(sx), float(sy))

    def horizontal_bounds(self, margin: float = 0.08) -> tuple[float, float]:
        """Return calibrated [min_x, max_x] iris ratio interval for on-screen gaze."""
        low = min(self.left_iris_x, self.right_iris_x) - margin
        high = max(self.left_iris_x, self.right_iris_x) + margin
        return (max(0.0, low), min(1.0, high))

    def vertical_bounds(self, margin: float = 0.08) -> tuple[float, float]:
        """Return calibrated [min_y, max_y] vertical iris ratio interval for 2D on-screen gaze."""
        low = min(self.up_iris_y, self.down_iris_y) - margin
        high = max(self.up_iris_y, self.down_iris_y) + margin
        return (max(0.0, low), min(1.0, high))


@dataclass(slots=True)
class TaskResult:
    """Standardized output contract returned by every SenseGuard station module."""

    task_name: str
    completed: bool
    risk_score: float | None
    confidence: float
    duration_s: float
    metrics: dict[str, float | int | str | bool] = field(default_factory=dict)
    series: dict[str, list[float]] = field(default_factory=dict)
    notes: str = ""
    error_reason: str | None = None

    def __post_init__(self) -> None:
        if self.task_name not in TASK_NAMES:
            raise ValueError(
                f"Invalid task_name {self.task_name!r}; expected one of {TASK_NAMES}."
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"Confidence for {self.task_name!r} must be in [0.0, 1.0], got {self.confidence}."
            )
        if self.duration_s < 0.0:
            raise ValueError(
                f"duration_s for {self.task_name!r} cannot be negative: {self.duration_s}."
            )
        if self.completed:
            if self.risk_score is None:
                raise ValueError(
                    f"Completed task {self.task_name!r} must include a numeric risk_score."
                )
            if not 0.0 <= self.risk_score <= 100.0:
                raise ValueError(
                    f"risk_score for {self.task_name!r} must be in [0, 100], got {self.risk_score}."
                )
        elif self.risk_score is not None:
            raise ValueError(
                f"Incomplete task {self.task_name!r} must have risk_score=None, got {self.risk_score}."
            )

    def band(self, low_max: float = 33.0, medium_max: float = 66.0) -> str:
        """Return categorical risk label for this task."""
        return risk_band_for_score(self.risk_score, low_max=low_max, medium_max=medium_max)


@dataclass(slots=True)
class SessionReport:
    """Aggregated screening session output combining all completed stations."""

    session_id: str
    child_id: str
    age_years: int | None
    source_mode: str
    tasks: dict[str, TaskResult]
    overall_risk_score: float | None
    overall_risk_band: str
    weights_used: dict[str, float]
    completed_count: int
    gender: str | None = None
    summary_flags: list[str] = field(default_factory=list)
    disclaimer: str = DEFAULT_DISCLAIMER
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)

    def save_json(self, output_path: str | Path) -> Path:
        """Write session report JSON to disk, creating parent directories if needed."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, input_path: str | Path) -> SessionReport:
        """Deserialize a saved JSON report back into typed objects."""
        raw = json.loads(Path(input_path).read_text(encoding="utf-8"))
        tasks = {
            name: TaskResult(**payload) for name, payload in raw["tasks"].items()
        }
        age_years = raw.get("age_years")
        if age_years is None and raw.get("age_months") is not None:
            age_years = int(raw["age_months"]) // 12
        return cls(
            session_id=raw["session_id"],
            child_id=raw["child_id"],
            age_years=age_years,
            source_mode=raw["source_mode"],
            tasks=tasks,
            overall_risk_score=raw.get("overall_risk_score"),
            overall_risk_band=raw["overall_risk_band"],
            weights_used=raw["weights_used"],
            completed_count=raw["completed_count"],
            gender=normalize_gender(raw.get("gender")),
            summary_flags=raw.get("summary_flags", []),
            disclaimer=raw.get("disclaimer", DEFAULT_DISCLAIMER),
            created_at=raw["created_at"],
        )
