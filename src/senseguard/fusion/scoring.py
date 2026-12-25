"""Decision-level Weighted Scoring System for SenseGuard."""

from __future__ import annotations

from datetime import datetime

from senseguard.config import FusionConfig
from senseguard.schemas import (
    DEFAULT_DISCLAIMER,
    TARGET_AGE_MAX_YEARS,
    TARGET_AGE_MIN_YEARS,
    TASK_NAMES,
    SessionReport,
    TaskResult,
    normalize_gender,
    risk_band_for_score,
    sanitize_session_name,
)


def fuse_session(
    tasks: dict[str, TaskResult],
    fusion_config: FusionConfig,
    *,
    child_id: str = "anonymous",
    age_years: int | None = None,
    gender: str | None = None,
    source_mode: str = "live",
    session_id: str | None = None,
    disclaimer: str = DEFAULT_DISCLAIMER,
) -> SessionReport:
    """Combine completed task risk scores via renormalized weighted fusion.

    R_total = sum(w_i * S_i for completed i) / sum(w_i for completed i)
    Incomplete tasks are excluded from the denominator so uncooperative or
    skipped stations do not artificially bias the screening score toward zero.
    """
    completed_items: list[tuple[str, TaskResult, float]] = []
    summary_flags: list[str] = []

    if age_years is not None and not (TARGET_AGE_MIN_YEARS <= age_years <= TARGET_AGE_MAX_YEARS):
        summary_flags.append(
            f"Age {age_years} yr is outside the early-childhood target range "
            f"({TARGET_AGE_MIN_YEARS}-{TARGET_AGE_MAX_YEARS} years); preschool norms were applied."
        )

    for task_name in TASK_NAMES:
        result = tasks.get(task_name)
        if result is None:
            summary_flags.append(f"Task '{task_name}' was not executed.")
            continue
        if not result.completed or result.risk_score is None:
            reason = result.error_reason or "incomplete data"
            summary_flags.append(f"Task '{task_name}' incomplete ({reason}); excluded from fusion.")
            continue

        weight = fusion_config.weights.get(task_name, 0.0)
        if weight <= 0.0:
            summary_flags.append(f"Task '{task_name}' has zero weight and was ignored.")
            continue

        completed_items.append((task_name, result, weight))

        if result.confidence < fusion_config.min_confidence_warning:
            summary_flags.append(
                f"Low data quality warning on '{task_name}' "
                f"(confidence={result.confidence:.2f} < {fusion_config.min_confidence_warning:.2f})."
            )
        if result.risk_score > fusion_config.medium_max:
            summary_flags.append(
                f"Elevated indicator on '{task_name}' (risk={result.risk_score:.1f}/100)."
            )

    resolved_id = (
        sanitize_session_name(session_id)
        if session_id and session_id.strip()
        else _generate_session_id(child_id)
    )

    norm_gender = normalize_gender(gender)

    if not completed_items:
        return SessionReport(
            session_id=resolved_id,
            child_id=child_id,
            age_years=age_years,
            source_mode=source_mode,
            tasks=dict(tasks),
            overall_risk_score=None,
            overall_risk_band="Incomplete",
            weights_used={},
            completed_count=0,
            gender=norm_gender,
            summary_flags=summary_flags,
            disclaimer=disclaimer,
        )

    total_active_weight = sum(weight for _, _, weight in completed_items)
    weights_used = {
        name: round(weight / total_active_weight, 6)
        for name, _, weight in completed_items
    }
    weighted_sum = sum(
        (weight / total_active_weight) * float(result.risk_score)
        for _, result, weight in completed_items
        if result.risk_score is not None
    )
    overall_score = round(min(100.0, max(0.0, weighted_sum)), 2)
    overall_band = risk_band_for_score(
        overall_score,
        low_max=fusion_config.low_max,
        medium_max=fusion_config.medium_max,
    )

    if len(completed_items) < len(TASK_NAMES):
        summary_flags.append(
            f"Partial screening ({len(completed_items)}/{len(TASK_NAMES)} stations completed); "
            "interpret overall score cautiously."
        )

    return SessionReport(
        session_id=resolved_id,
        child_id=child_id,
        age_years=age_years,
        source_mode=source_mode,
        tasks=dict(tasks),
        overall_risk_score=overall_score,
        overall_risk_band=overall_band,
        weights_used=weights_used,
        completed_count=len(completed_items),
        gender=norm_gender,
        summary_flags=summary_flags,
        disclaimer=disclaimer,
    )


def _generate_session_id(child_id: str = "child") -> str:
    safe_child = sanitize_session_name(child_id or "child")
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    return f"{safe_child}_{stamp}"
