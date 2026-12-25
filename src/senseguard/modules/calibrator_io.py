"""Version-free JSON serialization and pure-NumPy inference for live calibrators.

Avoids Python / NumPy / scikit-learn pickle ABI breaks when deploying models
trained on Windows (e.g. Python 3.14 / NumPy 2.x) onto Raspberry Pi OS
(e.g. Python 3.11 / NumPy 1.x).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


class PortableLogisticModel:
    """Drop-in pure-NumPy inference adapter matching sklearn StandardScaler + LogisticRegression."""

    def __init__(
        self,
        *,
        mean: list[float],
        scale: list[float],
        coef: list[float],
        intercept: float,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        if not (len(self.mean) == len(self.scale) == len(self.coef) and len(self.mean) > 0):
            raise ValueError("PortableLogisticModel weight lengths must match and be non-empty.")

    def predict_proba_positive(self, x: Any) -> float:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if len(arr) != len(self.mean):
            raise ValueError(f"Expected {len(self.mean)} features, got {len(arr)}.")
        safe_scale = np.where(self.scale == 0.0, 1.0, self.scale)
        z = (arr - self.mean) / safe_scale
        logit = float(np.dot(z, self.coef) + self.intercept)
        clipped = max(-500.0, min(500.0, logit))
        return 1.0 / (1.0 + math.exp(-clipped))

    def predict_proba(self, X: Any) -> np.ndarray:
        mat = np.asarray(X, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        probs = np.empty((mat.shape[0], 2), dtype=np.float64)
        for i in range(mat.shape[0]):
            p1 = self.predict_proba_positive(mat[i])
            probs[i, 0] = 1.0 - p1
            probs[i, 1] = p1
        return probs

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "standard_scaler_logistic_regression",
            "mean": [float(v) for v in self.mean],
            "scale": [float(v) for v in self.scale],
            "coef": [float(v) for v in self.coef],
            "intercept": float(self.intercept),
        }


def extract_sklearn_logistic_weights(pipeline: Any) -> dict[str, Any]:
    """Extract plain JSON-safe weights from sklearn Pipeline(scaler, clf)."""
    steps = getattr(pipeline, "named_steps", None)
    if not isinstance(steps, dict):
        raise TypeError("Expected an sklearn Pipeline with named_steps.")
    scaler = steps.get("scaler")
    clf = steps.get("clf")
    if scaler is None or clf is None:
        raise ValueError(f"Pipeline must contain 'scaler' and 'clf' steps, got {list(steps)}.")
    coef_arr = np.asarray(clf.coef_, dtype=np.float64).reshape(-1)
    intercept_val = float(np.asarray(clf.intercept_, dtype=np.float64).reshape(-1)[0])
    return PortableLogisticModel(
        mean=np.asarray(scaler.mean_, dtype=np.float64).tolist(),
        scale=np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        coef=coef_arr.tolist(),
        intercept=intercept_val,
    ).to_dict()


def export_calibrator_json(
    payload: dict[str, Any],
    *,
    model_key: str,
    json_path: str | Path,
    extra_model_keys: tuple[str, ...] = (),
) -> Path:
    """Serialize a calibrator payload containing sklearn logistic pipeline(s) to portable JSON."""
    if model_key not in payload:
        raise KeyError(f"Calibrator payload missing model key {model_key!r}.")

    out_payload: dict[str, Any] = {
        "schema_version": 1,
        "model_key": model_key,
        "weights": extract_sklearn_logistic_weights(payload[model_key]),
    }
    extra_weights: dict[str, dict[str, Any]] = {}
    for ek in extra_model_keys:
        if ek in payload and payload[ek] is not None:
            extra_weights[ek] = extract_sklearn_logistic_weights(payload[ek])
    if extra_weights:
        out_payload["extra_weights"] = extra_weights

    skip_keys = {model_key, *extra_model_keys}
    for key, val in payload.items():
        if key in skip_keys:
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            out_payload[key] = val
        elif isinstance(val, list) and all(isinstance(v, (str, int, float, bool)) for v in val):
            out_payload[key] = val

    out_path = Path(json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_path


def _load_json_calibrator(json_path: Path, model_key: str) -> dict[str, Any] | None:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "weights" not in raw:
        return None
    w = raw["weights"]
    model = PortableLogisticModel(
        mean=w["mean"],
        scale=w["scale"],
        coef=w["coef"],
        intercept=w["intercept"],
    )
    resolved_key = str(raw.get("model_key", model_key))
    result = {
        k: v
        for k, v in raw.items()
        if k not in ("weights", "extra_weights", "model_key", "schema_version")
    }
    result[resolved_key] = model
    if model_key != resolved_key:
        result[model_key] = model

    extra = raw.get("extra_weights")
    if isinstance(extra, dict):
        for ek, ew in extra.items():
            if isinstance(ew, dict) and {"mean", "scale", "coef", "intercept"}.issubset(ew):
                result[str(ek)] = PortableLogisticModel(
                    mean=ew["mean"],
                    scale=ew["scale"],
                    coef=ew["coef"],
                    intercept=ew["intercept"],
                )
    return result


def load_calibrator(
    path_str: str | Path,
    *,
    model_key: str = "model",
) -> dict[str, Any] | None:
    """Load a portable JSON calibrator (preferred) or fall back to legacy joblib."""
    if not path_str:
        return None
    path = Path(path_str)

    if path.suffix.lower() == ".json":
        if not path.is_file():
            return None
        return _load_json_calibrator(path, model_key)

    # Prefer sibling .json automatically if caller passed default .joblib path
    if not path.is_file():
        sibling_json = path.with_suffix(".json")
        if sibling_json.is_file():
            return _load_json_calibrator(sibling_json, model_key)
        return None

    import joblib  # Lazy import so Pi inference never requires joblib/sklearn when JSON exists

    loaded = joblib.load(path)
    return loaded if isinstance(loaded, dict) and model_key in loaded else None
