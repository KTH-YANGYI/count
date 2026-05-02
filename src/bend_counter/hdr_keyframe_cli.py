from __future__ import annotations

import argparse
from pathlib import Path

from .hdr_export import save_hlg_single_frame_mov, save_quicklook_srgb_png, save_streamcopy_hdr_clip


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export HDR-preserving keyframe review artifacts.")
    parser.add_argument("--video", required=True, help="Path to the input HDR video.")
    parser.add_argument("--timestamp-sec", type=float, required=True, help="Target event timestamp in seconds.")
    parser.add_argument("--output", required=True, help="Output MOV path.")
    parser.add_argument(
        "--mode",
        choices=("single-frame-mov", "stream-copy-clip", "quicklook-srgb-png"),
        default="single-frame-mov",
        help=(
            "single-frame-mov isolates the target frame; stream-copy-clip preserves original packets around it; "
            "quicklook-srgb-png renders a single-frame HDR MOV through macOS QuickLook and bakes it to sRGB."
        ),
    )
    parser.add_argument("--clip-before-sec", type=float, default=0.10, help="Only for stream-copy-clip.")
    parser.add_argument("--clip-duration-sec", type=float, default=0.30, help="Only for stream-copy-clip.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    video_path = Path(args.video)
    output_path = Path(args.output)
    if args.mode == "quicklook-srgb-png":
        path = save_quicklook_srgb_png(
            video_path,
            timestamp_sec=args.timestamp_sec,
            output_path=output_path,
        )
    elif args.mode == "stream-copy-clip":
        path = save_streamcopy_hdr_clip(
            video_path,
            start_sec=args.timestamp_sec - args.clip_before_sec,
            duration_sec=args.clip_duration_sec,
            output_path=output_path,
        )
    else:
        path = save_hlg_single_frame_mov(
            video_path,
            timestamp_sec=args.timestamp_sec,
            output_path=output_path,
        )
    print(path)


if __name__ == "__main__":
    main()
