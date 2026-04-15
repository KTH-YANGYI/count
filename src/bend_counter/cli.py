from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import cv2

from .audio_processing import analyze_audio_file, extract_audio_from_video
from .config import load_config
from .fusion import run_audio_turning_point_counting
from .io_utils import make_run_artifacts, write_config_snapshot
from .reporting import build_events_rows, build_main_peaks_rows, write_events_csv, write_main_peaks_csv, write_summary
from .types import AnalysisSummary, AudioTurningPoint
from .visualization import plot_audio_envelope


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count bending events from audio extracted from an MP4 video.")
    parser.add_argument("--video", required=True, help="Path to the input MP4 file.")
    parser.add_argument("--output", required=True, help="Output directory for artifacts.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the config file.")
    return parser.parse_args()


def _read_video_fps(video_path: Path) -> float:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    return fps


def _serialize_turning_points(turning_points: list[AudioTurningPoint]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, point in enumerate(turning_points, start=1):
        rows.append(
            {
                "turning_point_id": index,
                "time_s": round(point.time_s, 6),
                "value": round(point.value, 6),
                "sample": point.sample,
                "source": point.source,
                "score": round(point.score, 6),
                "left_peak_time_s": "" if point.left_peak_time_s is None else round(point.left_peak_time_s, 6),
                "right_peak_time_s": "" if point.right_peak_time_s is None else round(point.right_peak_time_s, 6),
                "matched_peak_time_s": "" if point.matched_peak_time_s is None else round(point.matched_peak_time_s, 6),
                "peak_interval_index": "" if point.peak_interval_index is None else point.peak_interval_index,
            }
        )
    return rows


def run_single_video(
    video_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
) -> dict[str, object]:
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    config_path = Path(config_path).resolve()

    config = load_config(config_path)
    config["_config_path"] = str(config_path)

    artifacts = make_run_artifacts(output_dir)

    audio_target_sr = int(config["audio"]["target_sr"])
    extract_audio_from_video(video_path, artifacts.wav_path, audio_target_sr)
    audio = analyze_audio_file(artifacts.wav_path, config["audio"])
    fusion = run_audio_turning_point_counting(
        turning_points=audio.turning_points,
        audio_candidates=audio.candidates,
        match_window_s=float(config["audio"].get("turning_match_window_s", 0.45)),
    )
    fps = _read_video_fps(video_path)

    if bool(config["output"]["save_plots"]):
        plot_audio_envelope(audio, artifacts.audio_plot_path)

    event_rows = build_events_rows(fusion)
    main_peak_rows = build_main_peaks_rows(audio.candidates)
    turning_point_candidate_rows = _serialize_turning_points(audio.turning_point_candidates)
    turning_point_rows = _serialize_turning_points(audio.turning_points)

    summary = AnalysisSummary(
        video_path=str(video_path),
        final_count=fusion.final_count,
        audio_candidate_count=len(audio.candidates),
        unmatched_audio_events=fusion.unmatched_audio_events,
        fps=fps,
        used_audio_candidates=fusion.used_audio_candidates,
        notes=[
            "Valley-time mode: final_count is the number of filtered turning points detected from the trend envelope.",
            "Main peaks are detected first, then valleys are filtered by timing consistency, gap limits, and start/end margins.",
            "The current pipeline is audio-only and does not use video-side event detection.",
        ],
    )
    write_summary(artifacts.summary_path, summary)
    write_events_csv(artifacts.events_csv_path, fusion)
    write_main_peaks_csv(artifacts.main_peaks_csv_path, audio.candidates)

    snapshot = copy.deepcopy(config)
    snapshot.pop("_config_path", None)
    write_config_snapshot(artifacts.config_snapshot_path, snapshot)

    return {
        "final_count": fusion.final_count,
        "audio_candidates": len(audio.candidates),
        "used_audio_candidates": fusion.used_audio_candidates,
        "main_peak_times_s": [round(candidate.peak_time_s, 6) for candidate in audio.candidates],
        "turning_point_candidate_times_s": [round(point.time_s, 6) for point in audio.turning_point_candidates],
        "turning_point_times_s": [round(event.audio_time_s, 6) for event in fusion.events if event.audio_time_s is not None],
        "last_peak_plus_2s_s": None if not audio.candidates else round(audio.candidates[-1].peak_time_s + 2.0, 6),
        "summary_path": str(artifacts.summary_path),
        "events_csv_path": str(artifacts.events_csv_path),
        "main_peaks_csv_path": str(artifacts.main_peaks_csv_path),
        "wav_path": str(artifacts.wav_path),
        "audio_plot_path": str(artifacts.audio_plot_path),
        "config_snapshot_path": str(artifacts.config_snapshot_path),
        "events": event_rows,
        "main_peaks": main_peak_rows,
        "turning_point_candidates": turning_point_candidate_rows,
        "turning_points": turning_point_rows,
    }


def main() -> None:
    args = _parse_args()
    result = run_single_video(
        video_path=args.video,
        output_dir=args.output,
        config_path=args.config,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
