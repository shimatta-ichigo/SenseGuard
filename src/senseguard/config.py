"""Configuration loader and strict validation for SenseGuard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from senseguard.schemas import TASK_NAMES


def project_root() -> Path:
    """Return repository root directory (parent of src/)."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class HardwareConfig:
    gaze_camera_index: int
    stimming_camera_index: int
    balance_camera_index: int
    frame_width: int
    frame_height: int
    target_fps: int
    fourcc: str
    audio_sample_rate: int
    audio_channels: int
    audio_device_index: int | None
    hdmi_display: str = ":0"
    gaze_stimulus_video: Path | None = None
    balance_camera_2_index: int | None = None
    thermal_printer_device: str = "auto"
    thermal_printer_mac: str = ""
    thermal_printer_columns: int = 32
    thermal_auto_print: bool = True


@dataclass(frozen=True, slots=True)
class ModelPathsConfig:
    face_landmarker_path: Path
    pose_landmarker_path: Path
    silero_vad_path: Path
    face_landmarker_url: str
    pose_landmarker_url: str
    silero_vad_url: str


@dataclass(frozen=True, slots=True)
class FusionConfig:
    weights: dict[str, float]
    low_max: float
    medium_max: float
    min_confidence_warning: float


@dataclass(frozen=True, slots=True)
class AppConfig:
    project_name: str
    version: str
    disclaimer: str
    hardware: HardwareConfig
    models: ModelPathsConfig
    tasks: dict[str, dict[str, Any]]
    fusion: FusionConfig
    raw: dict[str, Any]


def _resolve_repo_path(value: str, base_dir: Path) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else (base_dir / candidate)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate SenseGuard YAML settings."""
    root = project_root()
    path = Path(config_path) if config_path else (root / "config" / "settings.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    hw_raw = raw["hardware"]
    hardware = HardwareConfig(
        gaze_camera_index=int(hw_raw["gaze_camera_index"]),
        stimming_camera_index=int(hw_raw["stimming_camera_index"]),
        balance_camera_index=int(hw_raw["balance_camera_index"]),
        balance_camera_2_index=(
            int(hw_raw["balance_camera_2_index"])
            if hw_raw.get("balance_camera_2_index") is not None
            else None
        ),
        frame_width=int(hw_raw["frame_width"]),
        frame_height=int(hw_raw["frame_height"]),
        target_fps=int(hw_raw["target_fps"]),
        fourcc=str(hw_raw["fourcc"]),
        audio_sample_rate=int(hw_raw["audio_sample_rate"]),
        audio_channels=int(hw_raw["audio_channels"]),
        audio_device_index=hw_raw.get("audio_device_index"),
        hdmi_display=str(hw_raw.get("hdmi_display", ":0")),
        gaze_stimulus_video=(
            _resolve_repo_path(str(hw_raw["gaze_stimulus_video"]), root)
            if hw_raw.get("gaze_stimulus_video")
            else None
        ),
        thermal_printer_device=str(hw_raw.get("thermal_printer_device", "auto") or "auto").strip(),
        thermal_printer_mac=str(hw_raw.get("thermal_printer_mac", "") or "").strip(),
        thermal_printer_columns=max(24, min(48, int(hw_raw.get("thermal_printer_columns", 32)))),
        thermal_auto_print=bool(hw_raw.get("thermal_auto_print", True)),
    )

    models_raw = raw["models"]
    models = ModelPathsConfig(
        face_landmarker_path=_resolve_repo_path(models_raw["face_landmarker_path"], root),
        pose_landmarker_path=_resolve_repo_path(models_raw["pose_landmarker_path"], root),
        silero_vad_path=_resolve_repo_path(
            models_raw.get("silero_vad_path", "models/silero_vad.onnx"), root
        ),
        face_landmarker_url=str(models_raw["face_landmarker_url"]),
        pose_landmarker_url=str(models_raw["pose_landmarker_url"]),
        silero_vad_url=str(
            models_raw.get(
                "silero_vad_url",
                "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
            )
        ),
    )

    fusion_raw = raw["fusion"]
    weights = {str(k): float(v) for k, v in fusion_raw["weights"].items()}
    missing_keys = [name for name in TASK_NAMES if name not in weights]
    if missing_keys:
        raise ValueError(f"Fusion config missing weights for tasks: {missing_keys}")
    if any(w < 0.0 for w in weights.values()):
        raise ValueError(f"Fusion weights must be non-negative, got {weights}")
    if sum(weights.values()) <= 0.0:
        raise ValueError("Sum of fusion weights must be strictly positive.")

    thresholds = fusion_raw["thresholds"]
    low_max = float(thresholds["low_max"])
    medium_max = float(thresholds["medium_max"])
    if not (0.0 < low_max < medium_max < 100.0):
        raise ValueError(
            f"Thresholds must satisfy 0 < low_max < medium_max < 100, got ({low_max}, {medium_max})."
        )

    fusion = FusionConfig(
        weights=weights,
        low_max=low_max,
        medium_max=medium_max,
        min_confidence_warning=float(fusion_raw["min_confidence_warning"]),
    )

    proj = raw["project"]
    return AppConfig(
        project_name=str(proj["name"]),
        version=str(proj["version"]),
        disclaimer=str(proj["disclaimer"]),
        hardware=hardware,
        models=models,
        tasks=dict(raw["tasks"]),
        fusion=fusion,
        raw=raw,
    )
