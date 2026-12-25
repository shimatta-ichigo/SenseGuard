"""Offline evaluation runner for public ASD video, skeleton, and audio datasets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.io import loadmat

from senseguard.config import load_config, project_root
from senseguard.modules.audio import analyze_audio_file
from senseguard.modules.balance import analyze_balance_video
from senseguard.modules.pose_utils import pose_frames_from_openpose_body25
from senseguard.modules.stimming import analyze_stimming_video, score_pose_sequence
from senseguard.schemas import TaskResult

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".gif"}


def _record_row(rows: list[dict[str, object]], dataset_tag: str, file_path: Path, res: TaskResult) -> None:
    row: dict[str, object] = {
        "dataset": dataset_tag,
        "file": file_path.name,
        "task": res.task_name,
        "completed": res.completed,
        "risk_score": res.risk_score,
        "confidence": res.confidence,
        "duration_s": res.duration_s,
        "error": res.error_reason or "",
    }
    row.update({f"metric_{k}": v for k, v in res.metrics.items()})
    rows.append(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SenseGuard modules on public datasets.")
    parser.add_argument("--stimming-videos", type=Path, help="Folder of raw videos (e.g., SSBD+).")
    parser.add_argument("--openpose-dir", type=Path, help="Folder of (T,25,3) .npy skeletons (e.g., MMASD/OpenPose ADOS).")
    parser.add_argument("--openpose-fps", type=float, default=30.0, help="FPS of OpenPose skeleton sequences.")
    parser.add_argument("--audio-dir", type=Path, help="Folder of .wav recordings (e.g., TalkBank/Mendeley).")
    parser.add_argument("--asdspeech-mat", type=Path, help="ASDSpeech .mat dataset to score with trained severity model.")
    parser.add_argument("--balance-videos", type=Path, help="Folder of balance beam trial videos.")
    parser.add_argument("--out-csv", type=Path, default=Path("data/datasets/eval_results.csv"))
    args = parser.parse_args()

    cfg = load_config()
    rows: list[dict[str, object]] = []

    if args.stimming_videos:
        for file_path in sorted(args.stimming_videos.rglob("*")):
            if file_path.suffix.lower() in VIDEO_EXTS:
                res = analyze_stimming_video(
                    file_path,
                    cfg.models.pose_landmarker_path,
                    cfg.tasks["stimming"],
                )
                _record_row(rows, "stimming_video", file_path, res)

    if args.openpose_dir:
        for file_path in sorted(args.openpose_dir.rglob("*.npy")):
            arr = np.load(file_path)
            frames = pose_frames_from_openpose_body25(arr, fps=args.openpose_fps)
            duration_s = len(arr) / args.openpose_fps if args.openpose_fps > 0 else 0.0
            res = score_pose_sequence(frames, len(arr), duration_s, cfg.tasks["stimming"])
            _record_row(rows, "openpose_skeleton", file_path, res)

    if args.audio_dir:
        for file_path in sorted(args.audio_dir.rglob("*.wav")):
            res = analyze_audio_file(
                file_path,
                cfg.tasks["audio"],
                target_sr=cfg.hardware.audio_sample_rate,
            )
            _record_row(rows, "audio_wav", file_path, res)

    if args.asdspeech_mat:
        model_bundle = joblib.load(project_root() / "models" / "asdspeech_severity_model.joblib")
        mat = loadmat(str(args.asdspeech_mat))
        num_mats = int(np.squeeze(mat["num_matrices"])) if "num_matrices" in mat else 10
        raw_feats = mat["features"]
        per_rec = raw_feats[np.arange(0, raw_feats.shape[0], num_mats)]
        y_ados = np.squeeze(mat["ADOS"]).astype(float) if "ADOS" in mat else None
        reg = model_bundle["ados_regressor"]
        for idx, entry in enumerate(per_rec):
            arr = np.asarray(entry[0], dtype=np.float64)[:, :49]
            vec = np.nan_to_num(np.concatenate([np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)]), nan=0.0)
            pred_ados = float(reg.predict([vec])[0])
            rows.append(
                {
                    "dataset": "asdspeech_mat",
                    "file": f"{args.asdspeech_mat.name}#rec_{idx}",
                    "task": "audio",
                    "completed": True,
                    "risk_score": round(min(100.0, max(0.0, pred_ados / 28.0 * 100.0)), 2),
                    "confidence": 1.0,
                    "duration_s": 0.0,
                    "error": "",
                    "metric_pred_ados": round(pred_ados, 2),
                    "metric_true_ados": round(float(y_ados[idx]), 2) if y_ados is not None else "",
                }
            )

    if args.balance_videos:
        for file_path in sorted(args.balance_videos.rglob("*")):
            if file_path.suffix.lower() in VIDEO_EXTS:
                res = analyze_balance_video(
                    file_path,
                    cfg.models.pose_landmarker_path,
                    cfg.tasks["balance"],
                )
                _record_row(rows, "balance_video", file_path, res)

    if not rows:
        print("No matching files processed. Provide at least one dataset directory argument.")
        return

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = args.out_csv.with_suffix(".summary.json")
    completed_scores = [float(r["risk_score"]) for r in rows if r["completed"] and r["risk_score"] is not None]
    summary = {
        "total_files": len(rows),
        "completed_files": len(completed_scores),
        "mean_risk_score": round(float(np.mean(completed_scores)), 2) if completed_scores else None,
        "csv_path": str(args.out_csv),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
