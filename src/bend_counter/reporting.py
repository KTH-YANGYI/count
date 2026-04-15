from __future__ import annotations

from pathlib import Path

from .io_utils import write_csv, write_json
from .types import AnalysisSummary, AudioCandidate, FusionResult


def build_events_rows(fusion_result: FusionResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for event in fusion_result.events:
        rows.append(
            {
                "event_id": event.event_id,
                "audio_time_s": "" if event.audio_time_s is None else round(event.audio_time_s, 6),
                "counted": event.counted,
                "confidence": event.confidence,
                "reason": event.reason,
                "audio_peaks_in_cycle": event.audio_peaks_in_cycle,
                "cycle_start_s": "" if event.cycle_start_s is None else round(event.cycle_start_s, 6),
                "cycle_end_s": "" if event.cycle_end_s is None else round(event.cycle_end_s, 6),
            }
        )
    return rows


def write_events_csv(path: str | Path, fusion_result: FusionResult) -> None:
    write_csv(
        path,
        fieldnames=[
            "event_id",
            "audio_time_s",
            "counted",
            "confidence",
            "reason",
            "audio_peaks_in_cycle",
            "cycle_start_s",
            "cycle_end_s",
        ],
        rows=build_events_rows(fusion_result),
    )


def _last_peak_plus_2s(audio_candidates: list[AudioCandidate]) -> float | None:
    if not audio_candidates:
        return None
    return round(audio_candidates[-1].peak_time_s + 2.0, 6)


def build_main_peaks_rows(audio_candidates: list[AudioCandidate]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, candidate in enumerate(audio_candidates, start=1):
        rows.append(
            {
                "marker_type": "main_peak",
                "peak_id": index,
                "peak_time_s": round(candidate.peak_time_s, 6),
                "peak_value": round(candidate.peak_value, 6),
                "peak_sample": candidate.peak_sample,
                "segment_start_s": round(candidate.start_time_s, 6),
                "segment_end_s": round(candidate.end_time_s, 6),
                "segment_start_sample": candidate.start_sample,
                "segment_end_sample": candidate.end_sample,
            }
        )
    extra_marker_time = _last_peak_plus_2s(audio_candidates)
    if extra_marker_time is not None:
        rows.append(
            {
                "marker_type": "last_peak_plus_2s",
                "peak_id": len(audio_candidates) + 1,
                "peak_time_s": extra_marker_time,
                "peak_value": "",
                "peak_sample": "",
                "segment_start_s": "",
                "segment_end_s": "",
                "segment_start_sample": "",
                "segment_end_sample": "",
            }
        )
    return rows


def write_main_peaks_csv(path: str | Path, audio_candidates: list[AudioCandidate]) -> None:
    write_csv(
        path,
        fieldnames=[
            "marker_type",
            "peak_id",
            "peak_time_s",
            "peak_value",
            "peak_sample",
            "segment_start_s",
            "segment_end_s",
            "segment_start_sample",
            "segment_end_sample",
        ],
        rows=build_main_peaks_rows(audio_candidates),
    )


def write_summary(path: str | Path, summary: AnalysisSummary) -> None:
    write_json(
        path,
        {
            "video_path": summary.video_path,
            "final_count": summary.final_count,
            "audio_candidate_count": summary.audio_candidate_count,
            "unmatched_audio_events": summary.unmatched_audio_events,
            "fps": summary.fps,
            "used_audio_candidates": summary.used_audio_candidates,
            "notes": summary.notes,
        },
    )
