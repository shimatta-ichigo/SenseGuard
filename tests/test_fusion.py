"""Unit tests for config validation, typed schemas, and weighted fusion."""

from __future__ import annotations

from pathlib import Path
import json

import pytest

from senseguard.config import FusionConfig, load_config
from senseguard.fusion.scoring import fuse_session
from senseguard.schemas import (
    SessionReport,
    TaskResult,
    risk_band_for_score,
    sanitize_session_name,
)
from senseguard.session_runner import finalize_and_save_session


def _make_task(
    name: str,
    score: float | None,
    *,
    completed: bool = True,
    confidence: float = 0.9,
) -> TaskResult:
    return TaskResult(
        task_name=name,
        completed=completed,
        risk_score=score if completed else None,
        confidence=confidence,
        duration_s=60.0 if completed else 0.0,
        error_reason=None if completed else "camera obstructed",
    )


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.project_name == "SenseGuard"
    assert pytest.approx(sum(cfg.fusion.weights.values())) == 1.0
    assert cfg.hardware.audio_sample_rate == 16000


def test_invalid_weights_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        load_config().raw.__repr__(),  # overwritten below
        encoding="utf-8",
    )
    import yaml

    data = load_config().raw
    data["fusion"]["weights"]["gaze"] = -0.1
    bad_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="non-negative"):
        load_config(bad_yaml)


def test_risk_band_boundaries() -> None:
    assert risk_band_for_score(None) == "Incomplete"
    assert risk_band_for_score(0.0) == "Low Risk"
    assert risk_band_for_score(33.0) == "Low Risk"
    assert risk_band_for_score(33.01) == "Medium Risk"
    assert risk_band_for_score(66.0) == "Medium Risk"
    assert risk_band_for_score(66.01) == "High Risk"
    assert risk_band_for_score(100.0) == "High Risk"


def test_task_result_validation() -> None:
    with pytest.raises(ValueError):
        TaskResult(
            task_name="unknown",
            completed=True,
            risk_score=50.0,
            confidence=0.8,
            duration_s=10.0,
        )
    with pytest.raises(ValueError):
        TaskResult(
            task_name="gaze",
            completed=True,
            risk_score=105.0,
            confidence=0.8,
            duration_s=10.0,
        )
    with pytest.raises(ValueError):
        TaskResult(
            task_name="gaze",
            completed=False,
            risk_score=20.0,
            confidence=0.5,
            duration_s=0.0,
        )


def test_weighted_fusion_all_completed() -> None:
    fusion_cfg = FusionConfig(
        weights={"gaze": 0.30, "stimming": 0.30, "audio": 0.25, "balance": 0.15},
        low_max=33.0,
        medium_max=66.0,
        min_confidence_warning=0.5,
    )
    tasks = {
        "gaze": _make_task("gaze", 20.0),
        "stimming": _make_task("stimming", 40.0),
        "audio": _make_task("audio", 80.0),
        "balance": _make_task("balance", 10.0),
    }
    # Expected: 0.30*20 + 0.30*40 + 0.25*80 + 0.15*10 = 6 + 12 + 20 + 1.5 = 39.5
    report = fuse_session(tasks, fusion_cfg, child_id="C001", age_years=4)
    assert report.overall_risk_score == pytest.approx(39.5)
    assert report.overall_risk_band == "Medium Risk"
    assert report.completed_count == 4
    assert any("Elevated indicator on 'audio'" in flag for flag in report.summary_flags)


def test_weighted_fusion_renormalizes_when_task_skipped() -> None:
    fusion_cfg = FusionConfig(
        weights={"gaze": 0.30, "stimming": 0.30, "audio": 0.25, "balance": 0.15},
        low_max=33.0,
        medium_max=66.0,
        min_confidence_warning=0.5,
    )
    tasks = {
        "gaze": _make_task("gaze", 80.0),
        "stimming": _make_task("stimming", 80.0),
        "audio": _make_task("audio", None, completed=False, confidence=0.1),
        "balance": _make_task("balance", 80.0, confidence=0.3),
    }
    # Active weights = 0.30 + 0.30 + 0.15 = 0.75; all 80 -> fused score still 80.0
    report = fuse_session(tasks, fusion_cfg)
    assert report.overall_risk_score == pytest.approx(80.0)
    assert report.overall_risk_band == "High Risk"
    assert report.completed_count == 3
    assert pytest.approx(sum(report.weights_used.values())) == 1.0
    assert any("audio" in flag and "excluded" in flag for flag in report.summary_flags)
    assert any("Low data quality warning on 'balance'" in flag for flag in report.summary_flags)


def test_weighted_fusion_all_incomplete() -> None:
    fusion_cfg = FusionConfig(
        weights={"gaze": 0.30, "stimming": 0.30, "audio": 0.25, "balance": 0.15},
        low_max=33.0,
        medium_max=66.0,
        min_confidence_warning=0.5,
    )
    tasks = {"gaze": _make_task("gaze", None, completed=False, confidence=0.0)}
    report = fuse_session(tasks, fusion_cfg)
    assert report.overall_risk_score is None
    assert report.overall_risk_band == "Incomplete"
    assert report.completed_count == 0


def test_session_report_json_roundtrip(tmp_path: Path) -> None:
    fusion_cfg = load_config().fusion
    tasks = {"gaze": _make_task("gaze", 25.0)}
    report = fuse_session(tasks, fusion_cfg, child_id="C007", age_years=11)
    saved = report.save_json(tmp_path / f"{report.session_id}.json")
    loaded = SessionReport.load_json(saved)
    assert loaded.session_id == report.session_id
    assert loaded.session_id.startswith("C007_")
    assert loaded.overall_risk_score == report.overall_risk_score
    assert loaded.age_years == 11
    assert loaded.tasks["gaze"].risk_score == 25.0


def test_simple_filename_sanitization_and_deduplication(tmp_path: Path) -> None:
    assert sanitize_session_name("  ahmad test.json ") == "ahmad_test"
    assert sanitize_session_name("///") == "session"

    cfg = load_config()
    tasks = {"gaze": _make_task("gaze", 20.0)}
    r1, p1 = finalize_and_save_session(
        tasks, cfg=cfg, child_id="Ali", age_years=11, session_name="ali_test", sessions_dir=tmp_path
    )
    r2, p2 = finalize_and_save_session(
        tasks, cfg=cfg, child_id="Ali", age_years=11, session_name="ali_test", sessions_dir=tmp_path
    )
    assert p1.name == "ali_test.json"
    assert p2.name == "ali_test_2.json"
    assert r1.session_id == "ali_test"
    assert r2.session_id == "ali_test_2"

    legacy = {
        "session_id": "sg-legacy",
        "child_id": "C-OLD",
        "age_months": 42,
        "source_mode": "replay",
        "tasks": {},
        "overall_risk_score": None,
        "overall_risk_band": "Incomplete",
        "weights_used": {},
        "completed_count": 0,
        "created_at": "2026-11-17T00:00:00+00:00",
    }
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = SessionReport.load_json(legacy_path)
    assert loaded.age_years == 3


def test_fusion_flags_age_outside_early_childhood_range() -> None:
    fusion_cfg = load_config().fusion
    tasks = {"gaze": _make_task("gaze", 20.0)}
    in_scope = fuse_session(tasks, fusion_cfg, child_id="C-4", age_years=4)
    out_scope = fuse_session(tasks, fusion_cfg, child_id="C-11", age_years=11)
    assert not any("outside the early-childhood target range" in f for f in in_scope.summary_flags)
    assert any("outside the early-childhood target range" in f for f in out_scope.summary_flags)
