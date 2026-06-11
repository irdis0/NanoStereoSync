"""FFmpeg filter graph construction and render execution."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import numpy as np

from nanostereo_sync.crop import CropBox
from nanostereo_sync.ffmpeg_util import resolve_ffmpeg

FFMPEG = resolve_ffmpeg() or "ffmpeg"


def fmt_seconds(x: float) -> str:
    return f"{x:.6f}"


def apply_alignment_filters(
    vf_chain: list[str],
    shift_x_px: float = 0.0,
    shift_y_px: float = 0.0,
    rotate_deg: float = 0.0,
) -> None:
    shift_x = int(round(float(shift_x_px)))
    shift_y = int(round(float(shift_y_px)))
    rotate_deg = float(rotate_deg)

    if abs(rotate_deg) > 1e-9:
        rotate_rad = rotate_deg * np.pi / 180.0
        vf_chain.append(f"rotate={rotate_rad:.12f}:ow=iw:oh=ih:c=black")

    if shift_x == 0 and shift_y == 0:
        return

    pad_x = abs(shift_x)
    pad_y = abs(shift_y)
    vf_chain.append(
        f"pad=iw+{2 * pad_x}:ih+{2 * pad_y}:{pad_x + shift_x}:{pad_y + shift_y}:black"
    )
    vf_chain.append(f"crop=iw-{2 * pad_x}:ih-{2 * pad_y}:{pad_x}:{pad_y}")


def apply_crop_filter(vf_chain: list[str], crop: CropBox) -> None:
    if crop.x == 0 and crop.y == 0:
        return
    vf_chain.append(f"crop={crop.width}:{crop.height}:{crop.x}:{crop.y}")


def detect_codec(preferred: str | None) -> str:
    if preferred and preferred != "auto":
        return preferred

    encoders = _list_encoders()
    if "hevc_nvenc" in encoders:
        return "hevc_nvenc"
    if "h264_nvenc" in encoders:
        return "h264_nvenc"
    if "libx265" in encoders:
        return "libx265"
    return "libx264"


def _list_encoders() -> set[str]:
    ffmpeg = resolve_ffmpeg()
    if not ffmpeg:
        return set()
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            check=True,
            text=True,
            capture_output=True,
        )
        return {line.split()[1] for line in result.stdout.splitlines() if line.strip().startswith(" ")}
    except (subprocess.CalledProcessError, IndexError):
        return set()


def build_video_encode_args(codec: str, crf: int, preset: str) -> list[str]:
    crf = max(0, min(51, int(crf)))
    if codec == "hevc_nvenc":
        return [
            "-c:v",
            "hevc_nvenc",
            "-rc",
            "vbr",
            "-cq",
            str(crf),
            "-b:v",
            "0",
            "-preset",
            preset if preset else "p4",
        ]
    if codec == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-rc",
            "vbr",
            "-cq",
            str(crf),
            "-b:v",
            "0",
            "-preset",
            preset if preset else "p4",
        ]
    if codec == "libx265":
        return ["-c:v", "libx265", "-crf", str(crf), "-preset", preset or "medium"]
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", preset or "medium"]


def build_render_command(
    left_video: str,
    right_video: str,
    output: str,
    analysis: dict[str, Any],
    height: int = 1080,
    crf: int = 23,
    preset: str = "medium",
    fps: float | None = None,
    audio_source: str = "left",
    alignment: dict[str, float] | None = None,
    crop: CropBox | None = None,
    codec: str = "auto",
    apply_drift: bool = True,
) -> list[str]:
    left_trim = analysis["left_trim_seconds"]
    right_trim = analysis["right_trim_seconds"]
    needs_drift = apply_drift and analysis["needs_drift_correction"]
    setpts_factor = analysis["video_setpts_factor_for_right"] if needs_drift else 1.0

    if fps is None:
        fps = min(analysis.get("left_fps", 30.0), analysis.get("right_fps", 30.0))

    alignment = alignment or {}
    shift_x = float(alignment.get("shift_x_px", 0.0))
    shift_y = float(alignment.get("shift_y_px", 0.0))
    rotate_deg = float(alignment.get("rotate_deg", 0.0))

    vf_left: list[str] = []
    af_left: list[str] = []
    vf_right: list[str] = []
    af_right: list[str] = []

    if left_trim > 0:
        vf_left.append(f"trim=start={fmt_seconds(left_trim)}")
        af_left.append(f"atrim=start={fmt_seconds(left_trim)}")
    if right_trim > 0:
        vf_right.append(f"trim=start={fmt_seconds(right_trim)}")
        af_right.append(f"atrim=start={fmt_seconds(right_trim)}")

    use_right_audio = audio_source in ("right", "mix")

    vf_left.append("setpts=PTS-STARTPTS")
    af_left.append("asetpts=N/SR/TB")
    vf_right.append("setpts=PTS-STARTPTS")
    if use_right_audio:
        af_right.append("asetpts=N/SR/TB")

    if needs_drift:
        vf_right.append(f"setpts={setpts_factor:.12f}*PTS")
        if use_right_audio:
            af_right.append(f"atempo={analysis['right_speed_factor']:.12f}")

    apply_alignment_filters(vf_right, shift_x_px=shift_x, shift_y_px=shift_y, rotate_deg=rotate_deg)

    if crop is not None:
        apply_crop_filter(vf_left, crop)
        apply_crop_filter(vf_right, crop)

    vf_left += [f"scale=-2:{height}", "setsar=1"]
    vf_right += [f"scale=-2:{height}", "setsar=1"]

    if fps:
        vf_left.append(f"fps={fps:.6f}")
        vf_right.append(f"fps={fps:.6f}")

    filter_parts = [
        f"[0:v]{','.join(vf_left)}[leftv]",
        f"[0:a]{','.join(af_left)}[lefta]",
        f"[1:v]{','.join(vf_right)}[rightv]",
        "[leftv][rightv]hstack=inputs=2:shortest=1[vout]",
    ]

    if audio_source == "right":
        filter_parts.insert(3, f"[1:a]{','.join(af_right)}[righta]")
        audio_map = "[righta]"
    elif audio_source == "mix":
        filter_parts.insert(3, f"[1:a]{','.join(af_right)}[righta]")
        filter_parts.append("[lefta][righta]amix=inputs=2:normalize=0[aout]")
        audio_map = "[aout]"
    else:
        audio_map = "[lefta]"

    filter_complex = ";".join(filter_parts)
    selected_codec = detect_codec(codec)

    cmd = [
        FFMPEG,
        "-y",
        "-i",
        left_video,
        "-i",
        right_video,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        audio_map,
    ]

    if fps:
        cmd += ["-r", f"{fps:.6f}", "-fps_mode", "cfr"]

    cmd += build_video_encode_args(selected_codec, crf, preset)
    cmd += [
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        output,
    ]
    return cmd


def run_render(cmd: list[str], dry_run: bool = False) -> None:
    print("\n>>>", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)
