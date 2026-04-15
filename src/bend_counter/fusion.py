from __future__ import annotations

from .types import AudioCandidate, AudioTurningPoint, FusionEvent, FusionResult


def run_audio_turning_point_counting(
    turning_points: list[AudioTurningPoint],
    audio_candidates: list[AudioCandidate],
    match_window_s: float = 0.45,
) -> FusionResult:
    if not turning_points:
        return FusionResult(
            events=[],
            final_count=0,
            unmatched_audio_events=len(audio_candidates),
            lag_s=0.0,
            match_window_s=match_window_s,
            used_audio_candidates=0,
        )

    matched_peak_indices: set[int] = set()
    events: list[FusionEvent] = []
    for point in sorted(turning_points, key=lambda item: item.time_s):
        nearby_peak_indices: list[int]
        if point.matched_peak_time_s is not None and audio_candidates:
            closest_idx = min(
                range(len(audio_candidates)),
                key=lambda idx: abs(audio_candidates[idx].peak_time_s - float(point.matched_peak_time_s)),
            )
            closest_gap = abs(audio_candidates[closest_idx].peak_time_s - float(point.matched_peak_time_s))
            nearby_peak_indices = [closest_idx] if closest_gap <= 1e-3 else []
        else:
            nearby_peak_indices = [
                idx
                for idx, candidate in enumerate(audio_candidates)
                if abs(candidate.peak_time_s - point.time_s) <= match_window_s
            ]
        matched_peak_indices.update(nearby_peak_indices)
        events.append(
            FusionEvent(
                event_id=len(events) + 1,
                audio_time_s=point.time_s,
                video_time_s=None,
                frame_idx=None,
                counted=True,
                confidence="high" if point.source != "silent_valley" else "medium",
                reason=point.source,
                score=point.score,
                audio_peaks_in_cycle=len(nearby_peak_indices),
                cycle_start_s=max(0.0, point.time_s - match_window_s),
                cycle_end_s=point.time_s + match_window_s,
            )
        )

    return FusionResult(
        events=events,
        final_count=len(events),
        unmatched_audio_events=max(0, len(audio_candidates) - len(matched_peak_indices)),
        lag_s=0.0,
        match_window_s=match_window_s,
        used_audio_candidates=len(matched_peak_indices),
    )
