"""Human-readable and JSON reporting."""

from __future__ import annotations

import json
from typing import Any


def print_sync_analysis(a: dict[str, Any]) -> None:
    print("\n=== AUDIO SYNC ANALYSIS ===")
    print(f"Left duration:  {a['left_duration']:.3f} s")
    print(f"Right duration: {a['right_duration']:.3f} s")
    print(f"Start offset:   {a['start_offset_seconds']:+.6f} s")
    print(f"Start confidence: {a['start_confidence']:.3f}")
    print(f"Start peak ratio: {a['start_peak_ratio']:.3f}")
    if a.get("low_confidence"):
        print("WARNING: Low sync confidence (peak ratio < 1.5). Verify clap or use --force-*-trim.")
    print(f"End residual:   {a['end_residual_seconds']:+.6f} s")
    print(f"End confidence: {a['end_confidence']:.3f}")
    print(f"Drift by end:   {a['drift_seconds']:+.6f} s ({a['drift_ms']:+.1f} ms)")
    print(f"Trim left:      {a['left_trim_seconds']:.6f} s")
    print(f"Trim right:     {a['right_trim_seconds']:.6f} s")
    print(f"Overlap:        {a['synced_duration_nominal']:.3f} s")
    print(f"Right setpts:   {a['video_setpts_factor_for_right']:.12f}")
    print(f"Right atempo:   {a['right_speed_factor']:.12f}")
    print(f"Drift correction: {a['needs_drift_correction']}")
    if a["start_offset_seconds"] > 0:
        print("Interpretation: LEFT started earlier -> trim LEFT.")
    elif a["start_offset_seconds"] < 0:
        print("Interpretation: RIGHT started earlier -> trim RIGHT.")
    else:
        print("Interpretation: starts appear aligned.")


def print_alignment_analysis(a: dict[str, Any]) -> None:
    print("\n=== STEREO ALIGNMENT ANALYSIS ===")
    print(f"Section: {a['section_start']:.3f} - {a['section_end']:.3f} s (synced timeline)")
    print(f"Samples used: {a['sample_count_used']} / {a['sample_count_requested']}")
    print(f"Median response: {a['median_response']:.3f}")
    print(f"Suggested RIGHT X shift: {a['suggested_right_shift_x_px']:+.3f} px")
    print(f"Suggested RIGHT Y shift: {a['suggested_right_shift_y_px']:+.3f} px")
    if not a["auto_horizontal"]:
        print("Horizontal auto-align: disabled (X forced to 0 unless --auto-align-horizontal)")


def print_alignment_apply(alignment: dict[str, float]) -> None:
    print("\n=== ALIGNMENT TO APPLY (RIGHT EYE) ===")
    print(f"Shift X: {alignment['shift_x_px']:+.3f} px")
    print(f"Shift Y: {alignment['shift_y_px']:+.3f} px")
    print(f"Rotate:  {alignment['rotate_deg']:+.3f} deg")


def print_crop_info(crop: dict[str, int]) -> None:
    print("\n=== COMMON CROP ===")
    print(f"Crop: x={crop['x']} y={crop['y']} w={crop['width']} h={crop['height']}")


def write_json_report(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nReport written to: {path}")
