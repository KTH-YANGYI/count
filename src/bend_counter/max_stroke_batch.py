from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io_utils import ensure_dir, write_csv, write_json
from .max_stroke import iter_video_files, run_max_stroke_video


SUMMARY_FIELDS = [
    "video",
    "video_path",
    "event_count",
    "candidate_count",
    "rejected_candidate_count",
    "filled_event_count",
    "low_confidence_event_count",
    "review_required_event_count",
    "valid_event_count",
    "phase_anomaly_event_count",
    "positive_phase_count",
    "negative_phase_count",
    "fps",
    "frame_count",
    "width",
    "height",
    "duration_sec",
    "estimated_period_sec",
    "events_csv_path",
    "valid_events_csv_path",
    "rejected_candidates_csv_path",
    "contact_sheet_path",
    "valid_contact_sheet_path",
    "summary_path",
    "keyframes_dir",
    "frame_strips_dir",
    "diagnostics_dir",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-extract max-stroke keyframes from videos in a directory.")
    parser.add_argument("--video-dir", required=True, help="Directory containing MOV/MP4 videos.")
    parser.add_argument("--output-root", required=True, help="Root output directory for per-video max-stroke artifacts.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the config file.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    video_dir = Path(args.video_dir).resolve()
    output_root = ensure_dir(Path(args.output_root).resolve())
    config_path = Path(args.config).resolve()

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for video_path in iter_video_files(video_dir):
        try:
            result = run_max_stroke_video(
                video_path=video_path,
                output_dir=output_root / video_path.stem,
                config_path=config_path,
            )
            rows.append(result)
        except Exception as exc:  # pragma: no cover - batch runtime path
            failures.append({"video": video_path.name, "error": f"{type(exc).__name__}: {exc}"})

    write_csv(output_root / "max_stroke_batch_summary.csv", SUMMARY_FIELDS, rows)
    write_json(output_root / "max_stroke_batch_summary.json", rows)
    write_json(output_root / "max_stroke_batch_failures.json", failures)
    payload = {
        "processed": len(rows),
        "failed": len(failures),
        "output_root": str(output_root),
        "summary_csv": str((output_root / "max_stroke_batch_summary.csv").resolve()),
        "summary_json": str((output_root / "max_stroke_batch_summary.json").resolve()),
        "failures_json": str((output_root / "max_stroke_batch_failures.json").resolve()),
        "failures": failures,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
