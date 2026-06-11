"""CLI entry point for NanoStereoSync."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from nanostereo_sync import __version__
from nanostereo_sync.audio_sync import analyze_sync, apply_overrides
from nanostereo_sync.crop import compute_common_crop
from nanostereo_sync.ffmpeg_render import build_render_command, detect_codec, run_render
from nanostereo_sync.probe import ProbeError, check_ffmpeg, probe_video
from nanostereo_sync.report import (
    print_alignment_analysis,
    print_alignment_apply,
    print_crop_info,
    print_sync_analysis,
    write_json_report,
)
from nanostereo_sync.stereo_align import analyze_stereo_alignment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanostereo-sync",
        description=(
            "Sync two DJI Nano videos by audio cross-correlation "
            "and render side-by-side stereo MP4."
        ),
    )
    parser.add_argument("left_video", help="Left-eye camera video")
    parser.add_argument("right_video", help="Right-eye camera video")
    parser.add_argument("--mode", choices=["analyze", "render"], default="analyze")
    parser.add_argument("-o", "--output", help="Output path (required for render mode)")
    parser.add_argument("--report-json", help="Write analysis report to JSON file")

    sync = parser.add_argument_group("audio sync")
    sync.add_argument("--start-analyze-seconds", type=float, default=300.0)
    sync.add_argument("--drift-probe-window", type=float, default=30.0)
    sync.add_argument("--end-margin", type=float, default=15.0)
    sync.add_argument("--sample-rate", type=int, default=2000)
    sync.add_argument("--max-lag", type=float, default=2.0)
    sync.add_argument("--disable-drift-correction", action="store_true")
    sync.add_argument("--force-left-trim", type=float, default=None)
    sync.add_argument("--force-right-trim", type=float, default=None)
    sync.add_argument(
        "--force",
        action="store_true",
        help="Proceed with render even when sync confidence is low",
    )

    align = parser.add_argument_group("alignment")
    align.add_argument("--auto-align-vertical", action="store_true", default=True)
    align.add_argument("--no-auto-align-vertical", action="store_false", dest="auto_align_vertical")
    align.add_argument("--auto-align-horizontal", action="store_true", default=False)
    align.add_argument("--align-section-start", type=float, default=2.0)
    align.add_argument("--align-section-duration", type=float, default=6.0)
    align.add_argument("--align-samples", type=int, default=5)
    align.add_argument("--align-analysis-width", type=int, default=640)
    align.add_argument("--align-crop-fraction", type=float, default=0.70)
    align.add_argument("--manual-right-shift-x", type=float, default=0.0)
    align.add_argument("--manual-right-shift-y", type=float, default=0.0)
    align.add_argument("--manual-right-rotate-deg", type=float, default=0.0)
    align.add_argument("--crop-padding", type=int, default=0)
    align.add_argument("--no-common-crop", action="store_true", help="Skip common crop step")

    out = parser.add_argument_group("output")
    out.add_argument("--height", type=int, default=1080)
    out.add_argument("--fps", type=float, default=None)
    out.add_argument(
        "--codec",
        choices=["auto", "hevc_nvenc", "h264_nvenc", "libx265", "libx264"],
        default="auto",
    )
    out.add_argument("--crf", type=int, default=23, help="Quality (lower=better)")
    out.add_argument("--preset", default="medium")
    out.add_argument("--audio-source", choices=["left", "right", "mix"], default="left")

    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()

    check_ffmpeg()
    left_info = probe_video(args.left_video)
    right_info = probe_video(args.right_video)

    print("=== INPUT ===")
    print(f"Left:  {left_info.path} ({left_info.width}x{left_info.height} @ {left_info.fps:.3f} fps, {left_info.duration:.2f}s)")
    print(f"Right: {right_info.path} ({right_info.width}x{right_info.height} @ {right_info.fps:.3f} fps, {right_info.duration:.2f}s)")
    if left_info.is_vfr or right_info.is_vfr:
        print("Note: VFR detected; output will be forced to CFR.")

    analysis = analyze_sync(
        args.left_video,
        args.right_video,
        left_duration=left_info.duration,
        right_duration=right_info.duration,
        left_fps=left_info.fps,
        right_fps=right_info.fps,
        start_analyze_seconds=args.start_analyze_seconds,
        drift_probe_window=args.drift_probe_window,
        end_margin=args.end_margin,
        sample_rate=args.sample_rate,
        max_lag=args.max_lag,
    )
    analysis = apply_overrides(
        analysis,
        force_left_trim=args.force_left_trim,
        force_right_trim=args.force_right_trim,
        disable_drift=args.disable_drift_correction,
    )
    print_sync_analysis(analysis)

    alignment: dict[str, float] = {
        "shift_x_px": float(args.manual_right_shift_x),
        "shift_y_px": float(args.manual_right_shift_y),
        "rotate_deg": float(args.manual_right_rotate_deg),
    }
    alignment_result: dict[str, Any] | None = None

    if args.auto_align_vertical or args.auto_align_horizontal:
        t_align = time.perf_counter()
        alignment_result = analyze_stereo_alignment(
            args.left_video,
            args.right_video,
            analysis,
            section_start=args.align_section_start,
            section_duration=args.align_section_duration,
            sample_count=args.align_samples,
            analysis_width=args.align_analysis_width,
            crop_fraction=args.align_crop_fraction,
            auto_horizontal=args.auto_align_horizontal,
        )
        print_alignment_analysis(alignment_result)
        print(f"Alignment analysis: {time.perf_counter() - t_align:.2f}s")

        if args.auto_align_horizontal:
            alignment["shift_x_px"] += alignment_result["suggested_right_shift_x_px"]
        if args.auto_align_vertical:
            alignment["shift_y_px"] += alignment_result["suggested_right_shift_y_px"]

    print_alignment_apply(alignment)

    crop_box = None
    crop_dict: dict[str, int] | None = None
    if not args.no_common_crop:
        crop_box = compute_common_crop(
            width=left_info.width,
            height=left_info.height,
            right_shift_x=alignment["shift_x_px"],
            right_shift_y=alignment["shift_y_px"],
            right_rotate_deg=alignment["rotate_deg"],
            crop_padding=args.crop_padding,
        )
        crop_dict = {
            "x": crop_box.x,
            "y": crop_box.y,
            "width": crop_box.width,
            "height": crop_box.height,
        }
        print_crop_info(crop_dict)

    selected_codec = detect_codec(args.codec)
    output_fps = args.fps if args.fps is not None else min(left_info.fps, right_info.fps)
    crop_w = crop_box.width if crop_box else left_info.width
    crop_h = crop_box.height if crop_box else left_info.height
    sbs_w = int(round(crop_w * args.height / crop_h)) * 2
    print("\n=== OUTPUT PLAN ===")
    print(f"Codec: {selected_codec}")
    print(f"Per-eye height: {args.height}")
    print(f"Approx SBS size: {sbs_w}x{args.height}")

    cmd = build_render_command(
        args.left_video,
        args.right_video,
        args.output or "output_sbs.mp4",
        analysis,
        height=args.height,
        crf=args.crf,
        preset=args.preset,
        fps=output_fps,
        audio_source=args.audio_source,
        alignment=alignment,
        crop=crop_box,
        codec=args.codec,
        apply_drift=not args.disable_drift_correction,
    )

    print("\n=== FFMPEG COMMAND ===")
    run_render(cmd, dry_run=True)

    payload: dict[str, Any] = {
        "version": __version__,
        "left_video": args.left_video,
        "right_video": args.right_video,
        "left_info": left_info.__dict__,
        "right_info": right_info.__dict__,
        "sync_analysis": analysis,
        "alignment": alignment,
        "alignment_analysis": alignment_result,
        "crop": crop_dict,
        "output": {
            "codec": selected_codec,
            "height_per_eye": args.height,
            "fps": output_fps,
            "audio_source": args.audio_source,
        },
        "ffmpeg_command": cmd,
        "elapsed_seconds": time.perf_counter() - t0,
    }

    if args.report_json:
        write_json_report(args.report_json, payload)

    return payload


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        result = run_pipeline(args)

        if args.mode == "render":
            if not args.output:
                print("ERROR: --output is required for render mode.", file=sys.stderr)
                return 2
            if result["sync_analysis"].get("low_confidence") and not args.force:
                if args.force_left_trim is None and args.force_right_trim is None:
                    print(
                        "ERROR: Low sync confidence. Re-check clap, use --force, or set --force-*-trim.",
                        file=sys.stderr,
                    )
                    return 1
            print(f"\nRendering to: {args.output}")
            t_render = time.perf_counter()
            run_render(result["ffmpeg_command"], dry_run=False)
            print(f"Render complete in {time.perf_counter() - t_render:.2f}s")
            print(f"Output: {args.output}")
        else:
            print("\nAnalyze mode complete. Use --mode render -o output.mp4 to create SBS video.")

        return 0

    except ProbeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except (RuntimeError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
