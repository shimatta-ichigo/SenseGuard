"""Lightweight Silero VAD (ONNX) speech probability estimator with safe CPU fallback."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import librosa
import numpy as np

SILERO_SR = 16000
SILERO_WINDOW_SAMPLES = 512
SILERO_CONTEXT_SAMPLES = 64


@lru_cache(maxsize=2)
def _load_silero_session(model_path_str: str) -> Any | None:
    """Load and cache a single-threaded ONNX Runtime session for Silero VAD."""
    if not model_path_str:
        return None
    path = Path(model_path_str)
    if not path.is_file():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def compute_silero_frame_probs(
    samples: np.ndarray,
    sample_rate: int,
    frame_times_ms: np.ndarray,
    model_path: str | Path,
) -> np.ndarray | None:
    """Compute speech probabilities aligned to frame_times_ms using Silero VAD v5 ONNX.

    Returns None if onnxruntime or the ONNX model file is unavailable so callers
    can fall back cleanly to classical RMS energy VAD.
    """
    sess = _load_silero_session(str(model_path))
    if sess is None:
        return None

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(audio) == 0:
        return np.zeros(len(frame_times_ms), dtype=np.float64)

    if sample_rate != SILERO_SR:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SILERO_SR).astype(np.float32)

    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)
    sr_arr = np.array(SILERO_SR, dtype=np.int64)

    n_chunks = max(1, int(np.ceil(len(audio) / SILERO_WINDOW_SAMPLES)))
    chunk_probs = np.empty(n_chunks, dtype=np.float64)
    chunk_centers_ms = np.empty(n_chunks, dtype=np.float64)

    for idx in range(n_chunks):
        start = idx * SILERO_WINDOW_SAMPLES
        chunk = audio[start : start + SILERO_WINDOW_SAMPLES]
        if len(chunk) < SILERO_WINDOW_SAMPLES:
            chunk = np.pad(chunk, (0, SILERO_WINDOW_SAMPLES - len(chunk)))
        model_in = np.concatenate([context, chunk.reshape(1, -1)], axis=1)
        out, state = sess.run(None, {"input": model_in, "state": state, "sr": sr_arr})
        context = model_in[:, -SILERO_CONTEXT_SAMPLES:]
        chunk_probs[idx] = float(out[0, 0])
        chunk_centers_ms[idx] = (start + 0.5 * SILERO_WINDOW_SAMPLES) * 1000.0 / SILERO_SR

    if len(frame_times_ms) == 0:
        return np.asarray([], dtype=np.float64)
    return np.interp(frame_times_ms, chunk_centers_ms, chunk_probs)
