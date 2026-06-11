"""Locate ffmpeg/ffprobe even when not yet on PATH (e.g. after winget install)."""

from __future__ import annotations

import glob
import os
import shutil


def _winget_ffmpeg_bins() -> list[str]:
    if os.name != "nt":
        return []
    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return []
    pattern = os.path.join(
        local,
        "Microsoft",
        "WinGet",
        "Packages",
        "Gyan.FFmpeg_*",
        "ffmpeg-*-full_build",
        "bin",
    )
    return sorted(glob.glob(pattern))


def resolve_tool(name: str) -> str | None:
    """Return absolute path to ffmpeg or ffprobe if available."""
    found = shutil.which(name)
    if found:
        return found
    for bin_dir in _winget_ffmpeg_bins():
        candidate = os.path.join(bin_dir, f"{name}.exe" if os.name == "nt" else name)
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_ffmpeg() -> str | None:
    return resolve_tool("ffmpeg")


def resolve_ffprobe() -> str | None:
    return resolve_tool("ffprobe")
