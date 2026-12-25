"""Evaluate scripted simulated screening sessions (Low/Medium/High) for IDP report tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from senseguard.config import project_root
from senseguard.schemas import TASK_NAMES, SessionReport

BANDS = ("Low Risk", "Medium Risk", "High Risk")
_PREFIX_TO_BAND = {
    "low": "Low Risk",
    "med": "Medium Risk",
    "medium": "Medium Risk",
    "high": "High Risk",
}


def _normalize_band(raw: str) -> str | None:
    cleaned = raw.strip().lower()
    if cleaned in ("low", "low risk"):
        return "Low Risk"
    if cleaned in ("med", "medium", "medium risk"):
        return "Medium Risk"
    if cleaned in ("high", "high risk"):
        return "High Risk"
    return None


def _infer_expected_band(stem: str) -> str | None:
    prefix = stem.lower().split("_", 1)[0]
    return _PREFIX_TO_BAND.get(prefix)


def evaluate_simulated_sessions(
    sessions_dir: Path,
    *,
    manifest_csv: Path | None = None,
) -> dict[str, Any]:
    """Compute 3x3 confusion matrix, accuracy, macro-F1, and repeatability over SessionReport JSONs."""
    manifest_map: dict[str, dict[str, str]] = {}
    if manifest_csv is not None and manifest_csv.is_file():
        with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = str(row.get("session_id", "")).strip()
                if sid.lower().endswith(".json"):
                    sid = sid[:-5]
                if sid:
                    manifest_map[sid] = dict(row)

    confusion = {true_b: {pred_b: 0 for pred_b in (*BANDS, "Incomplete")} for true_b in BANDS}
    per_expected_scores: dict[str, list[float]] = defaultdict(list)
    per_condition_hits: dict[str, list[int]] = defaultdict(list)
    station_completed_counts: dict[str, int] = {name: 0 for name in TASK_NAMES}
    rows_out: list[dict[str, Any]] = []

    evaluated = 0
    for json_path in sorted(sessions_dir.glob("*.json")):
        report = SessionReport.load_json(json_path)
        meta = manifest_map.get(report.session_id) or manifest_map.get(json_path.stem) or {}
        expected = (
            _normalize_band(meta["expected_band"])
            if "expected_band" in meta
            else _infer_expected_band(json_path.stem)
        )
        if expected is None:
            continue

        evaluated += 1
        pred = report.overall_risk_band if report.overall_risk_band in (*BANDS, "Incomplete") else "Incomplete"
        confusion[expected][pred] += 1
        correct = int(pred == expected)

        if report.overall_risk_score is not None:
            per_expected_scores[expected].append(float(report.overall_risk_score))

        for tname in TASK_NAMES:
            tres = report.tasks.get(tname)
            if tres is not None and tres.completed:
                station_completed_counts[tname] += 1

        condition_key = "|".join(
            f"{k}={meta[k]}"
            for k in ("lighting", "distance_m", "ambient_db")
            if meta.get(k)
        )
        if condition_key:
            per_condition_hits[condition_key].append(correct)

        rows_out.append(
            {
                "session_id": report.session_id,
                "expected_band": expected,
                "predicted_band": pred,
                "correct": correct,
                "overall_risk_score": report.overall_risk_score,
                "completed_count": report.completed_count,
                "condition": condition_key or "default",
            }
        )

    total_correct = sum(confusion[b][b] for b in BANDS)
    accuracy = (total_correct / evaluated) if evaluated > 0 else 0.0

    f1_scores: dict[str, float] = {}
    for b in BANDS:
        tp = confusion[b][b]
        fp = sum(confusion[other][b] for other in BANDS if other != b)
        fn = sum(confusion[b][pred] for pred in (*BANDS, "Incomplete") if pred != b)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_scores[b] = round((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)

    repeatability = {
        b: {
            "n": len(vals),
            "mean_score": round(float(np.mean(vals)), 2),
            "std_score": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2),
        }
        for b, vals in per_expected_scores.items()
    }

    condition_accuracy = {
        cond: {"n": len(hits), "accuracy": round(sum(hits) / len(hits), 4)}
        for cond, hits in sorted(per_condition_hits.items())
    }

    station_completion_rate = {
        name: round(cnt / evaluated, 4) if evaluated > 0 else 0.0
        for name, cnt in station_completed_counts.items()
    }

    return {
        "n_evaluated": evaluated,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(list(f1_scores.values()))), 4) if evaluated > 0 else 0.0,
        "per_band_f1": f1_scores,
        "confusion_matrix": confusion,
        "repeatability": repeatability,
        "station_completion_rate": station_completion_rate,
        "condition_accuracy": condition_accuracy,
        "sessions": rows_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate simulated SenseGuard trials into confusion/repeatability tables.")
    parser.add_argument("--sessions-dir", type=Path, default=project_root() / "data" / "sessions")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional CSV with session_id,expected_band,lighting,distance_m,ambient_db.")
    parser.add_argument("--out-dir", type=Path, default=project_root() / "data" / "benchmarks")
    args = parser.parse_args()

    summary = evaluate_simulated_sessions(args.sessions_dir, manifest_csv=args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    json_out = args.out_dir / "sim_eval_summary.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_out = args.out_dir / "sim_eval_table.csv"
    if summary["sessions"]:
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary["sessions"][0].keys()))
            writer.writeheader()
            writer.writerows(summary["sessions"])

    print(f"Evaluated {summary['n_evaluated']} simulated sessions | Acc={summary['accuracy']:.4f} | Macro-F1={summary['macro_f1']:.4f}")
    print(f"Saved -> {json_out}")


if __name__ == "__main__":
    main()
