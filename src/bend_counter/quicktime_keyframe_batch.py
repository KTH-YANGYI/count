from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path

from .hdr_export import save_quicklook_srgb_png


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render detected events as QuickTime-like sRGB PNG keyframes.")
    parser.add_argument("--video", required=True, help="Path to the input HDR video.")
    parser.add_argument("--events-csv", required=True, help="CSV with event_index and timestamp_sec columns.")
    parser.add_argument("--output-dir", required=True, help="Directory for sRGB PNG keyframes.")
    parser.add_argument("--timestamp-column", default="timestamp_sec")
    parser.add_argument("--event-index-column", default="event_index")
    parser.add_argument("--size", type=int, default=1920, help="QuickLook thumbnail max pixel size.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of events to render.")
    parser.add_argument(
        "--renderer",
        choices=("avfoundation", "quicklook"),
        default="avfoundation",
        help="avfoundation uses Apple's video frame generator; quicklook uses thumbnail rendering.",
    )
    parser.add_argument("--swift-cache-dir", default="/private/tmp/codex-clang-cache")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.renderer == "avfoundation":
        swift = shutil.which("swift")
        if swift is None:
            raise RuntimeError("swift is required for the AVFoundation renderer on macOS.")
        script_path = Path(__file__).resolve().parents[2] / "scripts" / "export_avfoundation_frames.swift"
        if not script_path.exists():
            raise RuntimeError(f"AVFoundation export script not found: {script_path}")
        command = [
            swift,
            str(script_path),
            "--video",
            str(video_path),
            "--events-csv",
            str(Path(args.events_csv)),
            "--output-dir",
            str(output_dir),
            "--timestamp-column",
            args.timestamp_column,
            "--event-index-column",
            args.event_index_column,
        ]
        if args.limit:
            command.extend(["--limit", str(args.limit)])
        env = dict(os.environ)
        env.setdefault("CLANG_MODULE_CACHE_PATH", args.swift_cache_dir)
        completed = subprocess.run(command, text=True, capture_output=True, env=env)
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "AVFoundation renderer failed.")
        if completed.stderr:
            print(completed.stderr, end="")
        return

    manifest_path = output_dir / "quicktime_srgb_manifest.csv"
    count = 0
    with Path(args.events_csv).open("r", encoding="utf-8", newline="") as source, manifest_path.open(
        "w", encoding="utf-8", newline=""
    ) as manifest:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(
            manifest,
            fieldnames=["event_index", "timestamp_sec", "output_path"],
        )
        writer.writeheader()
        for row in reader:
            if args.limit and count >= args.limit:
                break
            event_index = int(row[args.event_index_column])
            timestamp_sec = float(row[args.timestamp_column])
            output_path = output_dir / f"event_{event_index:04d}.png"
            rendered_path = save_quicklook_srgb_png(
                video_path,
                timestamp_sec,
                output_path,
                size=args.size,
            )
            writer.writerow(
                {
                    "event_index": event_index,
                    "timestamp_sec": f"{timestamp_sec:.6f}",
                    "output_path": str(rendered_path),
                }
            )
            count += 1
            print(f"{event_index},{timestamp_sec:.6f},{rendered_path}")
    print(f"rendered_count={count}")
    print(f"manifest={manifest_path.resolve()}")


if __name__ == "__main__":
    main()
