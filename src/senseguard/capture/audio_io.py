"""Contactless USB microphone capture, chime generation, and WAV I/O."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

AudioProgressCallback = Callable[[float, float, bool], None]


@dataclass(slots=True)
class AudioCaptureResult:
    """Captured or loaded audio buffer with optional single or multi-trial stimulus cue onsets."""

    samples: np.ndarray
    sample_rate: int
    duration_s: float
    stimulus_onset_ms: float | None = None
    stimulus_onsets_ms: tuple[float, ...] = ()
    cue_duration_ms: float = 0.0
    wav_path: Path | None = None


def generate_chime_wav(output_path: str | Path, sample_rate: int = 16000) -> Path:
    """Generate a gentle two-tone chime WAV for auditory response testing."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_s = 0.45
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False)
    tone = 0.25 * np.sin(2.0 * np.pi * 523.25 * t) + 0.18 * np.sin(2.0 * np.pi * 659.25 * t)
    envelope = np.hanning(len(t))
    audio = (tone * envelope).astype(np.float32)
    sf.write(str(path), audio, sample_rate)
    return path


def load_wav(wav_path: str | Path, target_sr: int = 16000) -> AudioCaptureResult:
    """Load an audio file as float32 mono samples resampled to target_sr."""
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    duration_s = float(len(mono) / sr) if sr > 0 else 0.0
    return AudioCaptureResult(samples=mono, sample_rate=sr, duration_s=duration_s, wav_path=path)


def record_with_prompt(
    *,
    record_duration_s: float = 8.0,
    pre_cue_silence_s: float = 1.0,
    cue_times_s: Sequence[float] | None = None,
    prompt_wav_path: str | Path | None = None,
    sample_rate: int = 16000,
    channels: int = 1,
    device_index: int | None = None,
    output_wav_path: str | Path | None = None,
    level_callback: AudioProgressCallback | None = None,
) -> AudioCaptureResult:
    """Record contactless microphone audio while logging exact single or multi-trial cue onsets.

    Uses a continuous InputStream so pre-cue baseline noise floor and post-cue
    reaction latencies stay sample-accurate on the same timeline. Audio prompt
    playback executes on a dedicated worker thread outside the PortAudio input
    callback to prevent ALSA xruns/deadlocks on Raspberry Pi.
    """
    if record_duration_s <= 0.0:
        raise ValueError(f"record_duration_s must be positive, got {record_duration_s}")
    if cue_times_s is not None and len(cue_times_s) > 0:
        resolved_cues_s = sorted(float(t) for t in cue_times_s)
        for t_cue in resolved_cues_s:
            if t_cue < 0.0 or t_cue >= record_duration_s:
                raise ValueError(
                    f"Each cue_times_s entry must lie inside [0, record_duration_s), got {t_cue}."
                )
    else:
        if pre_cue_silence_s < 0.0 or pre_cue_silence_s >= record_duration_s:
            raise ValueError("pre_cue_silence_s must lie inside [0, record_duration_s).")
        resolved_cues_s = [float(pre_cue_silence_s)]

    prompt_audio: np.ndarray | None = None
    prompt_sr = sample_rate
    cue_duration_ms = 0.0
    if prompt_wav_path is not None:
        loaded = load_wav(prompt_wav_path, target_sr=sample_rate)
        prompt_audio = loaded.samples
        prompt_sr = loaded.sample_rate
        cue_duration_ms = float(len(prompt_audio) * 1000.0 / prompt_sr) if prompt_sr > 0 else 0.0

    def _resolve_fallback_audio_params(dev_idx: int | None, target_sr: int, target_ch: int) -> tuple[int, int]:
        try:
            info = sd.query_devices(dev_idx, "input") if dev_idx is not None else sd.query_devices(kind="input")
            nat_sr = int(round(float(info.get("default_samplerate", target_sr) or target_sr)))
            max_ch = max(1, int(info.get("max_input_channels", target_ch) or target_ch))
            return nat_sr, max_ch
        except Exception:
            return 48000, max(1, target_ch)

    def _run_capture_pass(cap_sr: int, cap_ch: int) -> tuple[list[np.ndarray], list[float]]:
        total_frames = int(round(record_duration_s * cap_sr))
        cue_frame_targets = [int(round(t_s * cap_sr)) for t_s in resolved_cues_s]
        recorded_chunks: list[np.ndarray] = []
        captured_frames = 0
        latest_rms = 0.0
        next_cue_idx = 0
        triggered_onsets_ms: list[float] = []
        play_queue: queue.Queue[bool | None] = queue.Queue()
        done_event = threading.Event()
        lock = threading.Lock()

        def _playback_worker() -> None:
            # Execute sd.play outside the PortAudio C input callback to avoid ALSA deadlocks/xruns on Pi.
            if prompt_audio is None:
                return
            while True:
                try:
                    token = play_queue.get(timeout=record_duration_s + 2.0)
                except queue.Empty:
                    break
                if token is None:
                    break
                try:
                    sd.play(prompt_audio, samplerate=prompt_sr, blocking=False)
                except Exception:
                    # Headless Raspberry Pi without an attached speaker still captures mic audio cleanly.
                    pass

        def _callback(indata: np.ndarray, frames: int, _time_info: object, _status: object) -> None:
            nonlocal captured_frames, latest_rms, next_cue_idx
            with lock:
                remaining = total_frames - captured_frames
                if remaining <= 0:
                    done_event.set()
                    raise sd.CallbackStop()

                chunk = indata[:remaining].copy()
                recorded_chunks.append(chunk)
                latest_rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
                prev_frames = captured_frames
                captured_frames += len(chunk)

                if prompt_audio is not None:
                    while (
                        next_cue_idx < len(cue_frame_targets)
                        and prev_frames <= cue_frame_targets[next_cue_idx] <= captured_frames
                    ):
                        onset_ms = float(cue_frame_targets[next_cue_idx] * 1000.0 / cap_sr)
                        triggered_onsets_ms.append(onset_ms)
                        next_cue_idx += 1
                        play_queue.put_nowait(True)

                if captured_frames >= total_frames:
                    done_event.set()
                    raise sd.CallbackStop()

        stream = sd.InputStream(
            samplerate=cap_sr,
            channels=cap_ch,
            dtype="float32",
            device=device_index,
            callback=_callback,
        )
        playback_thread: threading.Thread | None = None
        if prompt_audio is not None:
            playback_thread = threading.Thread(target=_playback_worker, daemon=True)
            playback_thread.start()

        try:
            with stream:
                if level_callback is None:
                    done_event.wait(timeout=record_duration_s + 5.0)
                else:
                    max_wait = record_duration_s + 5.0
                    waited = 0.0
                    while not done_event.wait(timeout=0.05):
                        waited += 0.05
                        with lock:
                            cur_elapsed = captured_frames / float(cap_sr)
                            cur_rms = latest_rms
                            cur_cue = len(triggered_onsets_ms) > 0
                        level_callback(cur_elapsed, cur_rms, cur_cue)
                        if waited >= max_wait:
                            break
                    with lock:
                        cur_elapsed = captured_frames / float(cap_sr)
                        cur_rms = latest_rms
                        cur_cue = len(triggered_onsets_ms) > 0
                    level_callback(cur_elapsed, cur_rms, cur_cue)
        finally:
            if playback_thread is not None:
                play_queue.put(None)
                playback_thread.join(timeout=1.0)
            try:
                sd.stop()
            except Exception:
                pass

        return recorded_chunks, triggered_onsets_ms

    capture_sr = sample_rate
    try:
        recorded_chunks, triggered_onsets_ms = _run_capture_pass(sample_rate, channels)
    except sd.PortAudioError:
        nat_sr, max_ch = _resolve_fallback_audio_params(device_index, sample_rate, channels)
        first_ch = min(channels, max_ch)
        capture_sr = nat_sr
        if nat_sr == sample_rate and first_ch == channels:
            if max_ch == channels:
                raise
            recorded_chunks, triggered_onsets_ms = _run_capture_pass(nat_sr, max_ch)
        else:
            try:
                recorded_chunks, triggered_onsets_ms = _run_capture_pass(nat_sr, first_ch)
            except sd.PortAudioError:
                if max_ch == first_ch:
                    raise
                recorded_chunks, triggered_onsets_ms = _run_capture_pass(nat_sr, max_ch)

    if not recorded_chunks:
        mono = np.zeros(0, dtype=np.float32)
    else:
        stacked = np.concatenate(recorded_chunks, axis=0)
        mono = np.mean(stacked, axis=1).astype(np.float32) if stacked.ndim > 1 else stacked
        if capture_sr != sample_rate and len(mono) > 0:
            mono = librosa.resample(mono, orig_sr=capture_sr, target_sr=sample_rate).astype(np.float32)

    saved_path: Path | None = None
    if output_wav_path is not None:
        saved_path = Path(output_wav_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(saved_path), mono, sample_rate)

    onsets_tuple = tuple(triggered_onsets_ms)
    return AudioCaptureResult(
        samples=mono,
        sample_rate=sample_rate,
        duration_s=float(len(mono) / sample_rate) if sample_rate > 0 else 0.0,
        stimulus_onset_ms=onsets_tuple[0] if onsets_tuple else None,
        stimulus_onsets_ms=onsets_tuple,
        cue_duration_ms=cue_duration_ms if onsets_tuple else 0.0,
        wav_path=saved_path,
    )
