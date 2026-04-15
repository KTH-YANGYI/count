from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cli import run_single_video
from .io_utils import ensure_dir, write_csv, write_json


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-process all MP4 files in a directory.")
    parser.add_argument("--video-dir", required=True, help="Directory containing MP4 files.")
    parser.add_argument("--output-root", required=True, help="Root output directory for per-video results.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the config file.")
    return parser.parse_args()


def _serialize_peak_times(times_s: list[float]) -> str:
    return ";".join(f"{time_s:.6f}" for time_s in times_s)


def _build_artifact_summary_row(video_name: str, result: dict[str, object]) -> dict[str, object]:
    return {
        "video": video_name,
        "final_count": result["final_count"],
        "audio_candidates": result["audio_candidates"],
        "used_audio_candidates": result["used_audio_candidates"],
        "wav_path": result["wav_path"],
        "audio_plot_path": result["audio_plot_path"],
        "summary_path": result["summary_path"],
        "events_csv_path": result["events_csv_path"],
        "main_peaks_csv_path": result["main_peaks_csv_path"],
        "config_snapshot_path": result["config_snapshot_path"],
        "main_peak_times_s": result["main_peak_times_s"],
        "turning_point_candidate_times_s": result["turning_point_candidate_times_s"],
        "turning_point_times_s": result["turning_point_times_s"],
        "main_peaks": result["main_peaks"],
        "turning_point_candidates": result["turning_point_candidates"],
        "turning_points": result["turning_points"],
        "events": result["events"],
    }


def main() -> None:
    args = _parse_args()
    video_dir = Path(args.video_dir).resolve()
    output_root = ensure_dir(Path(args.output_root).resolve())
    config_path = Path(args.config).resolve()

    videos = sorted(video_dir.glob("*.mp4"), key=lambda p: int(p.stem))
    rows: list[dict[str, object]] = []
    peaks_rows: list[dict[str, object]] = []
    artifact_rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []

    for video_path in videos:
        try:
            result = run_single_video(
                video_path=video_path,
                output_dir=output_root / video_path.stem,
                config_path=config_path,
            )
            rows.append(
                {
                    "video": video_path.name,
                    "final_count": result["final_count"],
                    "audio_candidates": result["audio_candidates"],
                    "used_audio_candidates": result["used_audio_candidates"],
                    "summary_path": result["summary_path"],
                    "events_csv_path": result["events_csv_path"],
                    "main_peaks_csv_path": result["main_peaks_csv_path"],
                    "wav_path": result["wav_path"],
                }
            )
            peaks_rows.append(
                {
                    "video": video_path.name,
                    "peak_count": len(result["main_peak_times_s"]),
                    "peak_times_s": _serialize_peak_times(result["main_peak_times_s"]),
                    "last_peak_plus_2s_s": "" if result["last_peak_plus_2s_s"] is None else f"{result['last_peak_plus_2s_s']:.6f}",
                    "main_peaks_csv_path": result["main_peaks_csv_path"],
                }
            )
            artifact_rows.append(_build_artifact_summary_row(video_path.name, result))
        except Exception as exc:  # pragma: no cover - batch runtime path
            failures.append({"video": video_path.name, "error": f"{type(exc).__name__}: {exc}"})

    write_csv(
        output_root / "batch_counts.csv",
        fieldnames=[
            "video",
            "final_count",
            "audio_candidates",
            "used_audio_candidates",
            "summary_path",
            "events_csv_path",
            "main_peaks_csv_path",
            "wav_path",
        ],
        rows=rows,
    )
    write_csv(
        output_root / "batch_main_peaks.csv",
        fieldnames=[
            "video",
            "peak_count",
            "peak_times_s",
            "last_peak_plus_2s_s",
            "main_peaks_csv_path",
        ],
        rows=peaks_rows,
    )
    write_json(output_root / "batch_counts.json", rows)
    write_json(output_root / "batch_main_peaks.json", peaks_rows)
    write_json(output_root / "batch_failures.json", failures)
    write_json(
        output_root / "batch_artifact_summary.json",
        {
            "output_root": str(output_root),
            "config_path": str(config_path),
            "processed": len(rows),
            "failed": len(failures),
            "videos": artifact_rows,
            "failures": failures,
        },
    )

    payload = {
        "processed": len(rows),
        "failed": len(failures),
        "output_root": str(output_root),
        "summary_csv": str((output_root / "batch_counts.csv").resolve()),
        "main_peaks_summary_csv": str((output_root / "batch_main_peaks.csv").resolve()),
        "artifact_summary_json": str((output_root / "batch_artifact_summary.json").resolve()),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
