"""FFprobe wrappers for video metadata."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

from nanostereo_sync.ffmpeg_util import resolve_ffmpeg, resolve_ffprobe

FFPROBE = resolve_ffprobe() or "ffprobe"
FFMPEG = resolve_ffmpeg() or "ffmpeg"


class ProbeError(RuntimeError):
    """Raised when ffprobe cannot read a file."""


@dataclass
class VideoInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    video_codec: str
    audio_codec: str | None
    is_vfr: bool


def _run_ffprobe(path: str) -> dict:
    ffprobe = resolve_ffprobe()
    if not ffprobe:
        raise ProbeError(
            "ffprobe not found. Install FFmpeg (e.g. winget install Gyan.FFmpeg) "
            "and restart the terminal."
        )
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            path,
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


def parse_ffprobe_rate(rate_text: str | None) -> float | None:
    if not rate_text or rate_text in ("0/0", "N/A"):
        return None
    if "/" in rate_text:
        num, den = rate_text.split("/", 1)
        den_f = float(den)
        if den_f == 0:
            return None
        return float(num) / den_f
    return float(rate_text)


def probe_video(path: str) -> VideoInfo:
    info = _run_ffprobe(path)
    video_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]

    if not video_streams:
        raise ProbeError(f"No video stream found in: {path}")

    if not audio_streams:
        raise ProbeError(
            f"No audio stream found in: {path}. "
            "Re-record with audio enabled (clap sync requires audio)."
        )

    stream = video_streams[0]
    avg_fps = parse_ffprobe_rate(stream.get("avg_frame_rate"))
    r_fps = parse_ffprobe_rate(stream.get("r_frame_rate"))
    fps = avg_fps if avg_fps is not None else r_fps
    if fps is None:
        raise ProbeError(f"Could not determine frame rate for: {path}")

    is_vfr = (
        avg_fps is not None
        and r_fps is not None
        and abs(avg_fps - r_fps) > 0.5
    )

    if "format" not in info or "duration" not in info["format"]:
        raise ProbeError(f"Could not determine duration for: {path}")

    audio = audio_streams[0]
    return VideoInfo(
        path=path,
        duration=float(info["format"]["duration"]),
        width=int(stream.get("width", 0)),
        height=int(stream.get("height", 0)),
        fps=fps,
        has_audio=True,
        video_codec=stream.get("codec_name", "unknown"),
        audio_codec=audio.get("codec_name"),
        is_vfr=is_vfr,
    )


def check_ffmpeg() -> None:
    if not resolve_ffmpeg():
        raise ProbeError(
            "ffmpeg not found. Install FFmpeg (e.g. winget install Gyan.FFmpeg) "
            "and restart the terminal."
        )
