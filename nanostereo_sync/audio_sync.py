"""Audio extraction, envelope cross-correlation, and drift analysis."""

from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from typing import Any

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, correlation_lags

from nanostereo_sync.ffmpeg_util import resolve_ffmpeg

FFMPEG = resolve_ffmpeg() or "ffmpeg"

LOW_CONFIDENCE_PEAK_RATIO = 1.5


def run_ffmpeg(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    if capture:
        return subprocess.run(cmd, check=True, text=True, capture_output=True)
    return subprocess.run(cmd, check=True)


def extract_audio_segment(
    video_path: str,
    wav_path: str,
    start: float = 0.0,
    duration: float = 0.0,
    sample_rate: int = 2000,
) -> None:
    cmd = [FFMPEG, "-y"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", video_path]
    if duration and duration > 0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += [
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        wav_path,
    ]
    run_ffmpeg(cmd)


def load_wav_mono(path: str) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(path)
    original_dtype = data.dtype
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if np.issubdtype(original_dtype, np.integer):
        data /= np.iinfo(original_dtype).max
    return sr, data


def make_envelope(audio: np.ndarray, sr: int, env_rate: int = 200) -> tuple[np.ndarray, int]:
    win = max(1, sr // env_rate)
    usable = (len(audio) // win) * win
    audio = audio[:usable]
    if usable == 0:
        raise ValueError("Audio too short to analyze.")
    env = np.mean(np.abs(audio.reshape(-1, win)), axis=1)
    env = np.diff(env, prepend=env[0])
    env -= np.mean(env)
    std = np.std(env)
    if std > 1e-9:
        env /= std
    return env, env_rate


def _peak_confidence(corr: np.ndarray) -> tuple[int, float, float]:
    top_index = int(np.argmax(corr))
    top = float(corr[top_index])
    if len(corr) > 1:
        corr_copy = np.array(corr, copy=True)
        corr_copy[top_index] = -np.inf
        second = float(np.max(corr_copy))
        peak_ratio = top / second if abs(second) > 1e-9 else float("inf")
        confidence = 0.0 if abs(top) < 1e-9 else (top - second) / abs(top)
    else:
        peak_ratio = float("inf")
        confidence = 1.0
    return top_index, confidence, peak_ratio


def estimate_offset_seconds_original(left_wav: str, right_wav: str) -> dict[str, float]:
    sr_l, left_audio = load_wav_mono(left_wav)
    sr_r, right_audio = load_wav_mono(right_wav)
    if sr_l != sr_r:
        raise ValueError(f"Sample rates do not match: {sr_l} vs {sr_r}")

    left_env, env_rate = make_envelope(left_audio, sr_l)
    right_env, _ = make_envelope(right_audio, sr_r)

    corr = correlate(left_env, right_env, mode="full", method="fft")
    lags = correlation_lags(len(left_env), len(right_env), mode="full")
    top_index, confidence, peak_ratio = _peak_confidence(corr)
    best_lag = int(lags[top_index])

    # positive lag => left started earlier => trim left
    offset_sec = best_lag / env_rate
    return {
        "offset_sec": offset_sec,
        "confidence": confidence,
        "peak_ratio": peak_ratio,
        "best_lag": float(best_lag),
        "env_rate": float(env_rate),
    }


def read_wav_mono_16bit(path: str) -> tuple[int, np.ndarray]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.getnframes()
        raw = wf.readframes(frames)
    if width != 2:
        raise RuntimeError(f"Expected 16-bit PCM WAV, got sample width {width} bytes")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    data /= 32768.0
    return sr, data


def build_feature(audio: np.ndarray, sr: int, feature_rate: int = 200) -> tuple[np.ndarray, int]:
    if len(audio) < sr // 2:
        raise RuntimeError("Audio segment too short for reliable sync analysis.")
    audio = audio - np.mean(audio)
    peak = np.max(np.abs(audio))
    if peak > 1e-9:
        audio = audio / peak
    block = max(1, sr // feature_rate)
    usable = (len(audio) // block) * block
    audio = audio[:usable]
    if usable == 0:
        raise RuntimeError("Audio segment became empty during feature extraction.")
    shaped = audio.reshape(-1, block)
    env = np.mean(np.abs(shaped), axis=1)
    env = np.diff(env, prepend=env[0])
    env = env - np.mean(env)
    std = np.std(env)
    if std > 1e-9:
        env = env / std
    return env.astype(np.float32), feature_rate


def estimate_offset_seconds_limited(
    left_wav: str, right_wav: str, max_lag_seconds: float = 2.0
) -> dict[str, float]:
    sr_l, left_audio = read_wav_mono_16bit(left_wav)
    sr_r, right_audio = read_wav_mono_16bit(right_wav)
    if sr_l != sr_r:
        raise RuntimeError(f"Mismatched sample rates: {sr_l} vs {sr_r}")

    left_feat, feat_rate = build_feature(left_audio, sr_l)
    right_feat, _ = build_feature(right_audio, sr_r)

    corr = np.correlate(left_feat, right_feat, mode="full")
    lags = np.arange(-len(right_feat) + 1, len(left_feat))

    max_lag = int(round(max_lag_seconds * feat_rate))
    keep = np.abs(lags) <= max_lag
    corr = corr[keep]
    lags = lags[keep]

    top_index, confidence, peak_ratio = _peak_confidence(corr)
    best_lag = int(lags[top_index])
    best_offset = best_lag / feat_rate

    return {
        "offset_sec": best_offset,
        "confidence": confidence,
        "peak_ratio": peak_ratio,
        "best_lag": float(best_lag),
        "env_rate": float(feat_rate),
    }


def estimate_offset_between_segments(
    left_video: str,
    right_video: str,
    left_start: float,
    right_start: float,
    duration: float,
    sample_rate: int = 2000,
    max_lag_seconds: float = 2.0,
    mode: str = "limited",
) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as td:
        left_wav = os.path.join(td, "left.wav")
        right_wav = os.path.join(td, "right.wav")
        extract_audio_segment(
            left_video, left_wav, start=left_start, duration=duration, sample_rate=sample_rate
        )
        extract_audio_segment(
            right_video, right_wav, start=right_start, duration=duration, sample_rate=sample_rate
        )
        if mode == "original":
            return estimate_offset_seconds_original(left_wav, right_wav)
        return estimate_offset_seconds_limited(left_wav, right_wav, max_lag_seconds=max_lag_seconds)


def analyze_sync(
    left_video: str,
    right_video: str,
    left_duration: float,
    right_duration: float,
    left_fps: float,
    right_fps: float,
    start_analyze_seconds: float = 300.0,
    drift_probe_window: float = 30.0,
    end_margin: float = 15.0,
    sample_rate: int = 2000,
    max_lag: float = 2.0,
) -> dict[str, Any]:
    begin_window = min(start_analyze_seconds, left_duration, right_duration)
    if begin_window < 1.0:
        raise RuntimeError("Videos are too short for reliable analysis (need >= 1s).")

    start_result = estimate_offset_between_segments(
        left_video,
        right_video,
        left_start=0.0,
        right_start=0.0,
        duration=begin_window,
        sample_rate=sample_rate,
        mode="original",
    )
    start_offset = start_result["offset_sec"]
    start_conf = start_result["confidence"]
    start_peak_ratio = start_result["peak_ratio"]

    left_trim = max(0.0, start_offset)
    right_trim = max(0.0, -start_offset)
    synced_duration_nominal = min(left_duration - left_trim, right_duration - right_trim)

    if synced_duration_nominal < 2.0:
        raise RuntimeError("Not enough overlapping material after initial sync (< 2s).")

    effective_end_margin = min(end_margin, synced_duration_nominal * 0.15)
    end_window = min(drift_probe_window, max(2.0, synced_duration_nominal * 0.25))
    min_probe_start = synced_duration_nominal * 0.3
    synced_probe_start = max(
        min_probe_start,
        synced_duration_nominal - effective_end_margin - end_window,
    )
    remaining = synced_duration_nominal - synced_probe_start
    if remaining < 1.0:
        end_window = max(1.0, remaining)
        synced_probe_start = max(0.0, synced_duration_nominal - end_window)

    left_end_start = left_trim + synced_probe_start
    right_end_start = right_trim + synced_probe_start

    end_result = estimate_offset_between_segments(
        left_video,
        right_video,
        left_start=left_end_start,
        right_start=right_end_start,
        duration=end_window,
        sample_rate=sample_rate,
        max_lag_seconds=max_lag,
        mode="limited",
    )
    end_residual = end_result["offset_sec"]
    end_conf = end_result["confidence"]
    end_peak_ratio = end_result["peak_ratio"]

    end_global_offset = start_offset + end_residual
    drift_seconds = end_global_offset - start_offset

    if start_offset >= 0:
        left_p0 = start_offset
        right_p0 = 0.0
    else:
        left_p0 = 0.0
        right_p0 = -start_offset

    if end_global_offset >= 0:
        right_p1 = right_end_start
        left_p1 = right_p1 + end_global_offset
    else:
        left_p1 = left_end_start
        right_p1 = left_p1 - end_global_offset

    output_span = left_p1 - left_p0
    right_span = right_p1 - right_p0
    drift_model_valid = output_span > 0 and right_span > 0

    if drift_model_valid:
        video_setpts_factor = output_span / right_span
        right_speed_factor = right_span / output_span
        needs_drift = abs(drift_seconds) >= 0.100
    else:
        video_setpts_factor = 1.0
        right_speed_factor = 1.0
        needs_drift = False
        drift_seconds = 0.0

    low_confidence = start_peak_ratio < LOW_CONFIDENCE_PEAK_RATIO

    return {
        "left_duration": left_duration,
        "right_duration": right_duration,
        "left_fps": left_fps,
        "right_fps": right_fps,
        "analysis_window_begin": begin_window,
        "analysis_window_end": end_window,
        "start_offset_seconds": start_offset,
        "start_confidence": start_conf,
        "start_peak_ratio": start_peak_ratio,
        "low_confidence": low_confidence,
        "end_residual_seconds": end_residual,
        "end_confidence": end_conf,
        "end_peak_ratio": end_peak_ratio,
        "end_global_offset_seconds": end_global_offset,
        "drift_seconds": drift_seconds,
        "drift_ms": drift_seconds * 1000.0,
        "left_trim_seconds": left_trim,
        "right_trim_seconds": right_trim,
        "synced_duration_nominal": synced_duration_nominal,
        "left_point0": left_p0,
        "right_point0": right_p0,
        "left_point1": left_p1,
        "right_point1": right_p1,
        "video_setpts_factor_for_right": video_setpts_factor,
        "right_speed_factor": right_speed_factor,
        "needs_drift_correction": needs_drift,
        "drift_model_valid": drift_model_valid,
    }


def apply_overrides(
    analysis: dict[str, Any],
    force_left_trim: float | None = None,
    force_right_trim: float | None = None,
    disable_drift: bool = False,
) -> dict[str, Any]:
    a = dict(analysis)

    if force_left_trim is not None and force_right_trim is not None:
        raise RuntimeError("Use only one of force_left_trim or force_right_trim, not both.")

    if force_left_trim is not None:
        a["left_trim_seconds"] = max(0.0, float(force_left_trim))
        a["right_trim_seconds"] = 0.0
        a["start_offset_seconds"] = a["left_trim_seconds"]
        a["start_confidence"] = 1.0
        a["low_confidence"] = False

    if force_right_trim is not None:
        a["left_trim_seconds"] = 0.0
        a["right_trim_seconds"] = max(0.0, float(force_right_trim))
        a["start_offset_seconds"] = -a["right_trim_seconds"]
        a["start_confidence"] = 1.0
        a["low_confidence"] = False

    if disable_drift:
        a["needs_drift_correction"] = False
        a["video_setpts_factor_for_right"] = 1.0
        a["right_speed_factor"] = 1.0
        a["drift_seconds"] = 0.0
        a["drift_ms"] = 0.0
        a["end_residual_seconds"] = 0.0
        a["end_global_offset_seconds"] = a["start_offset_seconds"]

    return a
