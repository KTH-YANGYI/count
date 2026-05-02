from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from .avfoundation_export import AVFrameRequest, export_avfoundation_frames
from .hdr_export import find_ffprobe
from .io_utils import ensure_dir
from .max_stroke import iter_video_files


@dataclass(frozen=True)
class FrameRequest:
    event_index: int
    timestamp_sec: float
    frame_index: int | None
    source: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export selected iPhone video frames with macOS AVFoundation/ColorSync."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-path", "--video", dest="video_path", help="Path to one MOV/MP4/M4V file.")
    source.add_argument("--video-dir", help="Directory containing MOV/MP4/M4V files.")
    parser.add_argument("--output-dir", required=True, help="Root directory for AV frame artifacts.")
    parser.add_argument("--events-csv", help="Optional CSV with selected event timestamps.")
    parser.add_argument("--timestamp-column", default="timestamp_sec")
    parser.add_argument("--event-index-column", default="event_index")
    parser.add_argument("--frame-times-sec", default="", help="Comma-separated timestamps to export.")
    parser.add_argument("--frame-indices", default="", help="Comma-separated zero-based PTS-sorted frame indices.")
    parser.add_argument("--limit", type=int, default=0, help="Limit rows read from events CSV.")
    parser.add_argument(
        "--preserve-orientation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the video track orientation transform.",
    )
    parser.add_argument(
        "--tone-map-hdr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bake AVFoundation/CoreImage output to SDR sRGB images.",
    )
    parser.add_argument(
        "--output-format",
        choices=("png", "jpg", "jpeg", "tiff"),
        default="png",
        help="Still-image format for exported frames.",
    )
    parser.add_argument("--clang-cache-dir", default="/private/tmp/codex-clang-cache")
    return parser.parse_args()


def _ratio(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _parse_float_list(value: str) -> list[float]:
    if not value.strip():
        return []
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _parse_int_list(value: str) -> list[int]:
    if not value.strip():
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _run_json(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    return json.loads(completed.stdout)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_ffprobe_metadata(video_path: Path, output_dir: Path) -> dict[str, Any]:
    ffprobe = find_ffprobe()
    payload = _run_json(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
    )
    _write_json(output_dir / "metadata_ffprobe.json", payload)
    return payload


def _read_packet_pts(video_path: Path, output_dir: Path) -> tuple[list[float], dict[str, Any]]:
    ffprobe = find_ffprobe()
    payload = _run_json(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "json",
            str(video_path),
        ]
    )
    pts = sorted(float(packet["pts_time"]) for packet in payload.get("packets", []) if "pts_time" in packet)
    durations = [float(packet["duration_time"]) for packet in payload.get("packets", []) if "duration_time" in packet]
    intervals = [right - left for left, right in zip(pts, pts[1:])]

    def top_counts(values: list[float]) -> list[dict[str, Any]]:
        counter = Counter(round(value, 6) for value in values)
        return [{"seconds": key, "count": count} for key, count in counter.most_common(8)]

    summary = {
        "pts_count": len(pts),
        "first_pts_sec": pts[:5],
        "last_pts_sec": pts[-5:],
        "duration_top_counts": top_counts(durations),
        "interval_top_counts": top_counts(intervals),
        "interval_min_sec": min(intervals) if intervals else None,
        "interval_max_sec": max(intervals) if intervals else None,
    }
    _write_json(output_dir / "packet_timing_summary.json", summary)
    return pts, summary


def _video_stream(metadata: dict[str, Any]) -> dict[str, Any]:
    for stream in metadata.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream
    return {}


def _metadata_summary(video_path: Path, ffprobe_metadata: dict[str, Any], timing_summary: dict[str, Any]) -> dict[str, Any]:
    stream = _video_stream(ffprobe_metadata)
    format_info = ffprobe_metadata.get("format", {})
    dovi = [
        item
        for item in stream.get("side_data_list", [])
        if item.get("side_data_type") == "DOVI configuration record"
    ]
    return {
        "video_path": str(video_path),
        "duration_sec": float(format_info.get("duration", 0.0) or 0.0),
        "codec": stream.get("codec_name"),
        "codec_tag": stream.get("codec_tag_string"),
        "profile": stream.get("profile"),
        "pix_fmt": stream.get("pix_fmt"),
        "resolution": [stream.get("width"), stream.get("height")],
        "r_frame_rate": stream.get("r_frame_rate"),
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "r_frame_rate_float": _ratio(stream.get("r_frame_rate")),
        "avg_frame_rate_float": _ratio(stream.get("avg_frame_rate")),
        "time_base": stream.get("time_base"),
        "nb_frames": int(stream.get("nb_frames", 0) or 0),
        "color_range": stream.get("color_range"),
        "color_primaries": stream.get("color_primaries"),
        "color_transfer": stream.get("color_transfer"),
        "color_space": stream.get("color_space"),
        "dolby_vision": dovi,
        "packet_timing": timing_summary,
    }


def _load_requests(args: argparse.Namespace, packet_pts: list[float]) -> list[FrameRequest]:
    requests: list[FrameRequest] = []
    next_event_index = 1

    if args.events_csv:
        with Path(args.events_csv).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if args.limit and len(requests) >= args.limit:
                    break
                timestamp = float(row[args.timestamp_column])
                event_index = int(row.get(args.event_index_column) or next_event_index)
                requests.append(FrameRequest(event_index, timestamp, None, "events_csv"))
                next_event_index = max(next_event_index, event_index + 1)

    for timestamp in _parse_float_list(args.frame_times_sec):
        requests.append(FrameRequest(next_event_index, timestamp, None, "frame_times_sec"))
        next_event_index += 1

    for frame_index in _parse_int_list(args.frame_indices):
        if not 0 <= frame_index < len(packet_pts):
            raise RuntimeError(f"Frame index {frame_index} is outside the PTS table.")
        requests.append(FrameRequest(next_event_index, packet_pts[frame_index], frame_index, "frame_indices"))
        next_event_index += 1

    if not requests:
        raise RuntimeError("No frames requested. Pass --events-csv, --frame-times-sec, or --frame-indices.")
    return requests


def _write_requests(output_dir: Path, requests: list[FrameRequest]) -> Path:
    path = output_dir / "frame_requests.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["event_index", "timestamp_sec", "frame_index", "source"])
        writer.writeheader()
        for request in requests:
            writer.writerow(
                {
                    "event_index": request.event_index,
                    "timestamp_sec": f"{request.timestamp_sec:.6f}",
                    "frame_index": "" if request.frame_index is None else request.frame_index,
                    "source": request.source,
                }
            )
    return path.resolve()


def _run_one_video(args: argparse.Namespace, video_path: Path, root_output_dir: Path) -> dict[str, Any]:
    video_output_dir = ensure_dir(root_output_dir / video_path.stem)
    ffprobe_metadata = _read_ffprobe_metadata(video_path, video_output_dir)
    packet_pts, timing_summary = _read_packet_pts(video_path, video_output_dir)
    _write_json(video_output_dir / "metadata_summary.json", _metadata_summary(video_path, ffprobe_metadata, timing_summary))

    requests = _load_requests(args, packet_pts)
    frame_requests_path = _write_requests(video_output_dir, requests)
    frames_dir = ensure_dir(video_output_dir / "avfoundation_srgb")
    manifest_rows = export_avfoundation_frames(
        video_path,
        [AVFrameRequest(request.event_index, request.timestamp_sec) for request in requests],
        frames_dir,
        output_format=args.output_format,
        preserve_orientation=args.preserve_orientation,
        tone_map_hdr=args.tone_map_hdr,
        clang_cache_dir=args.clang_cache_dir,
    )

    payload = {
        "video_path": str(video_path),
        "output_dir": str(video_output_dir.resolve()),
        "frames_dir": str(frames_dir.resolve()),
        "frame_requests": str(frame_requests_path),
        "manifest": str((frames_dir / "avfoundation_srgb_manifest.csv").resolve()),
        "frame_count": len(manifest_rows),
    }
    _write_json(video_output_dir / "run_summary.json", payload)
    return payload


def main() -> None:
    args = _parse_args()
    root_output_dir = ensure_dir(Path(args.output_dir).resolve())
    if args.video_path:
        videos = [Path(args.video_path).resolve()]
    else:
        videos = [path.resolve() for path in iter_video_files(args.video_dir)]
    results = [_run_one_video(args, video_path, root_output_dir) for video_path in videos]
    print(json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
