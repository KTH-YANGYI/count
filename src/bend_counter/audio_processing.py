from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover - optional fallback
    imageio_ffmpeg = None
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d

from .types import AudioAnalysis, AudioCandidate, AudioTurningPoint


def extract_audio_from_video(video_path: str | Path, wav_path: str | Path, sr: int) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None and imageio_ffmpeg is not None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg is required for audio extraction but was not found on PATH and no bundled fallback is available."
        )

    output_path = Path(wav_path)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed to extract audio:\n"
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return output_path


def load_audio(wav_path: str | Path) -> tuple[int, np.ndarray]:
    sr, waveform = wavfile.read(str(wav_path))
    waveform = np.asarray(waveform)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if np.issubdtype(waveform.dtype, np.integer):
        peak = max(abs(np.iinfo(waveform.dtype).min), np.iinfo(waveform.dtype).max)
        waveform = waveform.astype(np.float32) / float(peak)
    else:
        waveform = waveform.astype(np.float32)

    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak > 0.0:
        waveform = waveform / peak
    return sr, waveform.astype(np.float32)


def bandpass_filter(x: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    nyquist = sr / 2.0
    low = max(1.0, min(low_hz, nyquist - 1.0))
    high = max(low + 1.0, min(high_hz, nyquist - 1.0))
    sos = signal.butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def compute_hilbert_envelope(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    return np.abs(signal.hilbert(x)).astype(np.float32)


def smooth_envelope(env: np.ndarray, sr: int, smooth_ms: float) -> np.ndarray:
    if env.size == 0:
        return env.astype(np.float32)
    window = max(1, int(round(sr * smooth_ms / 1000.0)))
    return uniform_filter1d(env, size=window, mode="nearest").astype(np.float32)


def compute_adaptive_thresholds(
    env: np.ndarray,
    sr: int,
    window_s: float,
    high_k: float,
    low_k: float,
) -> tuple[np.ndarray, np.ndarray]:
    if env.size == 0:
        empty = env.astype(np.float32)
        return empty, empty
    window = max(3, int(round(sr * window_s)))
    if window % 2 == 0:
        window += 1
    baseline = median_filter(env, size=window, mode="nearest")
    sigma = 1.4826 * median_filter(np.abs(env - baseline), size=window, mode="nearest")
    sigma = sigma + 1e-8
    threshold_hi = baseline + high_k * sigma
    threshold_lo = baseline + low_k * sigma
    return threshold_hi.astype(np.float32), threshold_lo.astype(np.float32)


def detect_audio_segments(
    env: np.ndarray,
    threshold_hi: np.ndarray,
    threshold_lo: np.ndarray,
    min_event_samples: int,
    max_event_samples: int | None,
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    in_event = False
    start_idx = 0
    for idx, value in enumerate(env):
        if not in_event and value >= threshold_hi[idx]:
            in_event = True
            start_idx = idx
        elif in_event and value <= threshold_lo[idx]:
            end_idx = idx
            length = end_idx - start_idx + 1
            if length >= min_event_samples and (
                max_event_samples is None or length <= max_event_samples
            ):
                segments.append((start_idx, end_idx))
            in_event = False
    if in_event:
        end_idx = len(env) - 1
        length = end_idx - start_idx + 1
        if length >= min_event_samples and (
            max_event_samples is None or length <= max_event_samples
        ):
            segments.append((start_idx, end_idx))
    return segments


def merge_segments(
    segments: list[tuple[int, int]],
    merge_gap_samples: int,
) -> list[tuple[int, int]]:
    if not segments:
        return []
    merged = [segments[0]]
    for start_idx, end_idx in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start_idx - prev_end <= merge_gap_samples:
            merged[-1] = (prev_start, max(prev_end, end_idx))
        else:
            merged.append((start_idx, end_idx))
    return merged


def pick_audio_main_peaks(
    env: np.ndarray,
    segments: list[tuple[int, int]],
    sr: int,
    min_cycle_gap_samples: int,
    prominence_quantile: float = 0.80,
    prominence_ratio: float = 0.45,
    lockout_samples: int = 0,
    prominence_threshold_scale: float = 0.85,
) -> list[AudioCandidate]:
    if env.size == 0:
        return []

    peak_indices, properties = signal.find_peaks(
        env,
        distance=max(1, min_cycle_gap_samples),
        prominence=0.0,
    )
    if peak_indices.size == 0:
        return []

    prominences = np.asarray(properties["prominences"], dtype=np.float32)
    left_bases = np.asarray(properties["left_bases"], dtype=np.int32)
    right_bases = np.asarray(properties["right_bases"], dtype=np.int32)
    quantile_threshold = float(np.quantile(prominences, prominence_quantile))
    ratio_threshold = float(np.max(prominences)) * float(prominence_ratio)
    prominence_threshold = max(quantile_threshold, ratio_threshold) * max(
        float(prominence_threshold_scale),
        0.0,
    )

    def resolve_bounds(peak_idx: int, fallback_start: int, fallback_end: int) -> tuple[int, int]:
        for start_idx, end_idx in segments:
            if start_idx <= peak_idx <= end_idx:
                return start_idx, end_idx
        return fallback_start, fallback_end

    candidate_rows: list[tuple[AudioCandidate, float, float]] = []
    for peak_idx, prominence, left_base, right_base in zip(
        peak_indices.tolist(),
        prominences.tolist(),
        left_bases.tolist(),
        right_bases.tolist(),
    ):
        if prominence < prominence_threshold:
            continue
        start_idx, end_idx = resolve_bounds(
            peak_idx=int(peak_idx),
            fallback_start=int(left_base),
            fallback_end=int(right_base),
        )
        peak_value = float(env[peak_idx])
        candidate_rows.append(
            (
                AudioCandidate(
                    start_sample=int(start_idx),
                    end_sample=int(end_idx),
                    peak_sample=int(peak_idx),
                    start_time_s=float(start_idx) / sr,
                    end_time_s=float(end_idx) / sr,
                    peak_time_s=float(peak_idx) / sr,
                    peak_value=peak_value,
                ),
                float(prominence),
                float(prominence) * (1.0 + peak_value),
            )
        )

    if lockout_samples <= 0 or len(candidate_rows) <= 1:
        return [candidate for candidate, _, _ in candidate_rows]

    # Group temporally close peaks and keep the strongest one in each lockout window.
    locked_candidates: list[AudioCandidate] = []
    group_start_sample = candidate_rows[0][0].peak_sample
    best_candidate, best_prominence, best_score = candidate_rows[0]
    for candidate, prominence, score in candidate_rows[1:]:
        if candidate.peak_sample - group_start_sample < lockout_samples:
            if (score, prominence, candidate.peak_value) > (
                best_score,
                best_prominence,
                best_candidate.peak_value,
            ):
                best_candidate = candidate
                best_prominence = prominence
                best_score = score
            continue

        locked_candidates.append(best_candidate)
        group_start_sample = candidate.peak_sample
        best_candidate = candidate
        best_prominence = prominence
        best_score = score

    locked_candidates.append(best_candidate)
    return locked_candidates


def filter_main_peaks_by_relative_height(
    candidates: list[AudioCandidate],
    min_relative_height: float = 0.50,
) -> list[AudioCandidate]:
    if len(candidates) <= 1:
        return candidates
    if min_relative_height <= 0.0:
        return candidates

    peak_values = np.asarray([candidate.peak_value for candidate in candidates], dtype=np.float32)
    reference_height = float(np.median(peak_values))
    if reference_height <= 0.0:
        return candidates

    min_allowed_height = reference_height * float(min_relative_height)
    filtered = [
        candidate
        for candidate in candidates
        if candidate.peak_value >= min_allowed_height
    ]
    return filtered or candidates


def filter_turning_points_by_consistent_level(
    turning_points: list[AudioTurningPoint],
    max_relative_deviation: float = 0.50,
    min_points: int = 3,
) -> list[AudioTurningPoint]:
    if len(turning_points) < max(1, int(min_points)):
        return turning_points
    if max_relative_deviation <= 0.0:
        return turning_points

    valley_values = np.asarray([point.value for point in turning_points], dtype=np.float32)
    reference_level = float(np.median(valley_values))
    if reference_level <= 1e-8:
        return turning_points

    min_allowed_level = reference_level * max(0.0, 1.0 - float(max_relative_deviation))
    max_allowed_level = reference_level * (1.0 + float(max_relative_deviation))
    filtered = [
        point
        for point in turning_points
        if min_allowed_level <= point.value <= max_allowed_level
    ]
    return filtered or turning_points


def filter_turning_points_by_max_gap(
    turning_points: list[AudioTurningPoint],
    max_gap_s: float = 2.5,
    reset_gap_s: float = 10.0,
) -> list[AudioTurningPoint]:
    if len(turning_points) <= 1:
        return turning_points
    if max_gap_s <= 0.0:
        return turning_points

    filtered = [turning_points[0]]
    for point in turning_points[1:]:
        gap_s = point.time_s - filtered[-1].time_s
        if gap_s <= float(max_gap_s) or gap_s >= float(reset_gap_s):
            filtered.append(point)
    return filtered


def filter_turning_points_near_video_end(
    turning_points: list[AudioTurningPoint],
    video_duration_s: float,
    end_margin_s: float = 1.0,
) -> list[AudioTurningPoint]:
    if not turning_points:
        return turning_points
    if end_margin_s <= 0.0:
        return turning_points

    cutoff_s = float(video_duration_s) - float(end_margin_s)
    filtered = [point for point in turning_points if point.time_s < cutoff_s]
    return filtered


def filter_turning_points_near_video_start(
    turning_points: list[AudioTurningPoint],
    start_margin_s: float = 1.0,
) -> list[AudioTurningPoint]:
    if not turning_points:
        return turning_points
    if start_margin_s <= 0.0:
        return turning_points

    filtered = [point for point in turning_points if point.time_s >= float(start_margin_s)]
    return filtered


def _validate_turning_drop(
    left_reference_value: float,
    valley_value: float,
    min_drop: float,
    min_drop_ratio: float,
    right_reference_value: float | None = None,
    min_reference_peak_for_ratio: float = 0.0,
) -> tuple[bool, float, float]:
    drop_candidates = [float(left_reference_value) - float(valley_value)]
    reference_candidates = [float(left_reference_value)]
    if right_reference_value is not None:
        drop_candidates.append(float(right_reference_value) - float(valley_value))
        reference_candidates.append(float(right_reference_value))

    drop = min(drop_candidates)
    reference_value = max(min(reference_candidates), 1e-6)
    drop_ratio = drop / reference_value
    ratio_allowed = reference_value >= float(min_reference_peak_for_ratio)
    passes = drop >= float(min_drop) or (
        ratio_allowed and drop_ratio >= float(min_drop_ratio)
    )
    return passes, float(drop), float(drop_ratio)


def compute_short_time_rms(waveform: np.ndarray, sr: int, window_ms: float) -> np.ndarray:
    if waveform.size == 0:
        return waveform.astype(np.float32)
    window = max(1, int(round(sr * window_ms / 1000.0)))
    power = np.square(waveform.astype(np.float32))
    smoothed_power = uniform_filter1d(power, size=window, mode="nearest")
    return np.sqrt(np.maximum(smoothed_power, 0.0)).astype(np.float32)


def build_turning_trend_envelope(
    source_envelope: np.ndarray,
    sr: int,
    trend_window_ms: float,
    smooth_ms: float,
    pre_smooth_ms: float,
) -> np.ndarray:
    if source_envelope.size == 0:
        return source_envelope.astype(np.float32)

    pre_smooth_window = max(1, int(round(sr * pre_smooth_ms / 1000.0)))
    denoised = uniform_filter1d(source_envelope, size=pre_smooth_window, mode="nearest").astype(np.float32)

    trend_window = max(3, int(round(sr * trend_window_ms / 1000.0)))
    if trend_window % 2 == 0:
        trend_window += 1
    trend = minimum_filter1d(denoised, size=trend_window, mode="nearest").astype(np.float32)

    smooth_window = max(1, int(round(sr * smooth_ms / 1000.0)))
    turning_envelope = uniform_filter1d(trend, size=smooth_window, mode="nearest")
    return turning_envelope.astype(np.float32)


def detect_turning_valleys_from_envelope(
    envelope: np.ndarray,
    sr: int,
    min_gap_samples: int,
    context_samples: int,
    min_drop: float,
    min_drop_ratio: float,
    tail_fraction: float = 0.20,
    analysis_end_sample: int | None = None,
    min_reference_peak_for_ratio: float = 0.0,
) -> list[AudioTurningPoint]:
    if envelope.size == 0:
        return []

    effective_end = envelope.size if analysis_end_sample is None else max(1, min(int(analysis_end_sample), envelope.size))
    effective_envelope = envelope[:effective_end]
    candidate_min_gap_samples = max(1, min_gap_samples // 4)
    valley_indices, _ = signal.find_peaks(
        -effective_envelope,
        distance=candidate_min_gap_samples,
        prominence=0.0,
    )
    tail_start_idx = int(round(max(0, effective_end - 1) * max(0.0, 1.0 - float(tail_fraction))))
    candidates: list[AudioTurningPoint] = []
    seen_samples: set[int] = set()
    for valley_idx in valley_indices.tolist():
        left_start = max(0, valley_idx - context_samples)
        right_end = min(effective_end, valley_idx + context_samples + 1)
        if left_start >= valley_idx:
            continue

        left_slice = effective_envelope[left_start:valley_idx]
        if left_slice.size == 0:
            continue

        left_offset = int(np.argmax(left_slice))
        left_peak_idx = left_start + left_offset
        valley_value = float(effective_envelope[valley_idx])
        left_peak_value = float(effective_envelope[left_peak_idx])

        use_left_only = valley_idx >= tail_start_idx or valley_idx + 1 >= right_end
        right_peak_idx: int | None = None
        right_peak_value: float | None = None
        if not use_left_only:
            right_slice = effective_envelope[valley_idx + 1 : right_end]
            if right_slice.size > 0:
                right_offset = int(np.argmax(right_slice))
                right_peak_idx = valley_idx + 1 + right_offset
                right_peak_value = float(effective_envelope[right_peak_idx])
            else:
                use_left_only = True

        passes, drop, drop_ratio = _validate_turning_drop(
            left_reference_value=left_peak_value,
            valley_value=valley_value,
            min_drop=min_drop,
            min_drop_ratio=min_drop_ratio,
            right_reference_value=None if use_left_only else right_peak_value,
            min_reference_peak_for_ratio=min_reference_peak_for_ratio,
        )
        if not passes:
            continue
        if valley_idx in seen_samples:
            continue
        seen_samples.add(int(valley_idx))

        candidates.append(
            AudioTurningPoint(
                sample=int(valley_idx),
                time_s=float(valley_idx) / sr,
                value=valley_value,
                source="silent_valley",
                score=max(float(drop), float(drop_ratio)),
                left_peak_time_s=float(left_peak_idx) / sr,
                right_peak_time_s=None if right_peak_idx is None else float(right_peak_idx) / sr,
            )
        )

    # Tail-end valleys may not form a two-sided local minimum; allow one left-referenced fallback.
    if tail_start_idx < effective_end - 1:
        tail_slice = effective_envelope[tail_start_idx:effective_end]
        if tail_slice.size > 0:
            tail_valley_idx = tail_start_idx + int(np.argmin(tail_slice))
            if all(abs(existing - tail_valley_idx) > 1 for existing in seen_samples):
                left_start = max(0, tail_valley_idx - context_samples)
                left_slice = effective_envelope[left_start:tail_valley_idx]
                if left_slice.size > 0:
                    left_peak_idx = left_start + int(np.argmax(left_slice))
                    left_peak_value = float(effective_envelope[left_peak_idx])
                    valley_value = float(effective_envelope[tail_valley_idx])
                    passes, drop, drop_ratio = _validate_turning_drop(
                        left_reference_value=left_peak_value,
                        valley_value=valley_value,
                        min_drop=min_drop,
                        min_drop_ratio=min_drop_ratio,
                        right_reference_value=None,
                        min_reference_peak_for_ratio=min_reference_peak_for_ratio,
                    )
                    if passes:
                        candidates.append(
                            AudioTurningPoint(
                                sample=int(tail_valley_idx),
                                time_s=float(tail_valley_idx) / sr,
                                value=valley_value,
                                source="silent_valley",
                                score=max(float(drop), float(drop_ratio)),
                                left_peak_time_s=float(left_peak_idx) / sr,
                                right_peak_time_s=None,
                            )
                        )

    candidates.sort(key=lambda item: item.time_s)
    return candidates


def select_turning_points_by_previous_alignment(
    candidates: list[AudioTurningPoint],
    target_gap_s: float = 2.0,
    min_gap_s: float = 0.40,
    max_gap_s: float = 2.50,
    reset_gap_s: float = 10.0,
    interval_min_gap_s: float = 1.20,
) -> list[AudioTurningPoint]:
    if len(candidates) <= 1:
        return candidates

    ordered = sorted(candidates, key=lambda item: item.time_s)
    selected: list[AudioTurningPoint] = [ordered[0]]
    cursor = 1

    while cursor < len(ordered):
        previous = selected[-1]
        future = [
            candidate
            for candidate in ordered[cursor:]
            if candidate.time_s - previous.time_s >= (
                float(interval_min_gap_s)
                if (
                    previous.peak_interval_index is not None
                    and candidate.peak_interval_index is not None
                    and previous.peak_interval_index == candidate.peak_interval_index
                )
                else float(min_gap_s)
            )
        ]
        if not future:
            break

        windowed = [
            candidate
            for candidate in future
            if candidate.time_s - previous.time_s <= float(max_gap_s)
        ]
        if not windowed:
            far_future = [
                candidate
                for candidate in future
                if candidate.time_s - previous.time_s >= float(reset_gap_s)
            ]
            if not far_future:
                break
            best = far_future[0]
            selected.append(best)
            while cursor < len(ordered) and ordered[cursor].time_s <= best.time_s:
                cursor += 1
            continue
        pool = windowed
        best = min(
            pool,
            key=lambda candidate: (
                abs((candidate.time_s - previous.time_s) - float(target_gap_s)),
                -candidate.score,
                candidate.time_s,
            ),
        )
        selected.append(best)
        while cursor < len(ordered) and ordered[cursor].time_s <= best.time_s:
            cursor += 1

    return selected


def detect_audio_turning_points(
    waveform: np.ndarray,
    sr: int,
    main_peaks: list[AudioCandidate],
    config: dict[str, float],
    source_envelope: np.ndarray | None = None,
) -> tuple[np.ndarray, list[AudioTurningPoint], list[AudioTurningPoint]]:
    turning_rms_window_ms = float(config.get("turning_rms_window_ms", 50.0))
    turning_trend_window_ms = float(config.get("turning_trend_window_ms", 320.0))
    turning_pre_smooth_ms = float(config.get("turning_pre_smooth_ms", 120.0))
    turning_smooth_ms = float(config.get("turning_smooth_ms", 550.0))
    turning_min_gap_ms = float(config.get("turning_min_gap_ms", 1200.0))
    turning_context_ms = float(config.get("turning_context_ms", 900.0))
    turning_min_drop = float(config.get("turning_min_drop", 0.010))
    turning_min_drop_ratio = float(config.get("turning_min_drop_ratio", 0.08))
    turning_min_reference_peak_for_ratio = float(
        config.get("turning_min_reference_peak_for_ratio", 0.0)
    )
    turning_target_gap_s = float(config.get("turning_target_gap_s", 2.0))
    turning_selection_min_gap_s = float(config.get("turning_selection_min_gap_s", 0.40))
    turning_selection_max_gap_s = float(config.get("turning_selection_max_gap_s", 2.50))
    turning_selection_reset_gap_s = float(config.get("turning_selection_reset_gap_s", 10.0))
    turning_interval_min_gap_s = float(config.get("turning_interval_min_gap_s", 1.20))
    turning_valley_max_relative_deviation = float(
        config.get("turning_valley_max_relative_deviation", 0.50)
    )
    turning_valley_consistency_min_points = int(
        config.get("turning_valley_consistency_min_points", 3)
    )
    turning_end_margin_s = float(config.get("turning_end_margin_s", 1.0))
    turning_start_margin_s = float(config.get("turning_start_margin_s", 1.0))
    turning_tail_fraction = float(config.get("turning_tail_fraction", 0.20))

    if source_envelope is None:
        source_envelope = compute_short_time_rms(waveform, sr, turning_rms_window_ms)
    turning_envelope = build_turning_trend_envelope(
        source_envelope=source_envelope.astype(np.float32),
        sr=sr,
        trend_window_ms=turning_trend_window_ms,
        smooth_ms=turning_smooth_ms,
        pre_smooth_ms=turning_pre_smooth_ms,
    )

    valley_candidates = detect_turning_valleys_from_envelope(
        envelope=turning_envelope,
        sr=sr,
        min_gap_samples=max(1, int(round(sr * turning_min_gap_ms / 1000.0))),
        context_samples=max(1, int(round(sr * turning_context_ms / 1000.0))),
        min_drop=turning_min_drop,
        min_drop_ratio=turning_min_drop_ratio,
        tail_fraction=turning_tail_fraction,
        analysis_end_sample=None,
        min_reference_peak_for_ratio=turning_min_reference_peak_for_ratio,
    )
    raw_valley_candidates = [
        AudioTurningPoint(
            sample=point.sample,
            time_s=point.time_s,
            value=point.value,
            source=point.source,
            score=point.score,
            left_peak_time_s=point.left_peak_time_s,
            right_peak_time_s=point.right_peak_time_s,
            matched_peak_time_s=point.matched_peak_time_s,
            peak_interval_index=point.peak_interval_index,
        )
        for point in valley_candidates
    ]
    if len(main_peaks) >= 2:
        peak_times = [candidate.peak_time_s for candidate in main_peaks]
        for point in valley_candidates:
            point.peak_interval_index = None
            for idx in range(len(peak_times) - 1):
                if peak_times[idx] <= point.time_s <= peak_times[idx + 1]:
                    point.peak_interval_index = idx
                    break
        for point in raw_valley_candidates:
            point.peak_interval_index = None
            for idx in range(len(peak_times) - 1):
                if peak_times[idx] <= point.time_s <= peak_times[idx + 1]:
                    point.peak_interval_index = idx
                    break
    valley_candidates = select_turning_points_by_previous_alignment(
        valley_candidates,
        target_gap_s=turning_target_gap_s,
        min_gap_s=turning_selection_min_gap_s,
        max_gap_s=turning_selection_max_gap_s,
        reset_gap_s=turning_selection_reset_gap_s,
        interval_min_gap_s=turning_interval_min_gap_s,
    )
    valley_candidates = filter_turning_points_by_consistent_level(
        valley_candidates,
        max_relative_deviation=turning_valley_max_relative_deviation,
        min_points=turning_valley_consistency_min_points,
    )
    valley_candidates = filter_turning_points_by_max_gap(
        valley_candidates,
        max_gap_s=turning_selection_max_gap_s,
        reset_gap_s=turning_selection_reset_gap_s,
    )
    valley_candidates = filter_turning_points_near_video_start(
        valley_candidates,
        start_margin_s=turning_start_margin_s,
    )
    valley_candidates = filter_turning_points_near_video_end(
        valley_candidates,
        video_duration_s=float(turning_envelope.size) / sr,
        end_margin_s=turning_end_margin_s,
    )
    return turning_envelope, raw_valley_candidates, valley_candidates


def analyze_audio_waveform(waveform: np.ndarray, sr: int, config: dict[str, float]) -> AudioAnalysis:
    filtered = bandpass_filter(
        waveform,
        sr,
        float(config["bandpass_low_hz"]),
        float(config["bandpass_high_hz"]),
    )
    envelope = compute_hilbert_envelope(filtered)
    envelope = smooth_envelope(envelope, sr, float(config["envelope_smooth_ms"]))
    threshold_hi, threshold_lo = compute_adaptive_thresholds(
        envelope,
        sr,
        float(config["baseline_window_s"]),
        float(config["high_k"]),
        float(config["low_k"]),
    )
    min_event_samples = max(1, int(round(sr * float(config["min_event_ms"]) / 1000.0)))
    max_event_samples = int(round(sr * float(config["max_event_ms"]) / 1000.0))
    merge_gap_samples = int(round(sr * float(config["merge_gap_ms"]) / 1000.0))
    min_cycle_gap_samples = int(round(sr * float(config["min_cycle_gap_ms"]) / 1000.0))
    main_peak_lockout_samples = int(
        round(sr * float(config.get("main_peak_lockout_ms", 0.0)) / 1000.0)
    )
    main_peak_prominence_quantile = float(config.get("main_peak_prominence_quantile", 0.80))
    main_peak_prominence_ratio = float(config.get("main_peak_prominence_ratio", 0.45))
    main_peak_prominence_threshold_scale = float(
        config.get("main_peak_prominence_threshold_scale", 0.85)
    )
    main_peak_min_relative_height = float(config.get("main_peak_min_relative_height", 0.50))

    segments = detect_audio_segments(
        envelope,
        threshold_hi,
        threshold_lo,
        min_event_samples=min_event_samples,
        max_event_samples=max_event_samples,
    )
    merged_segments = merge_segments(segments, merge_gap_samples)
    candidates = pick_audio_main_peaks(
        envelope,
        merged_segments,
        sr,
        min_cycle_gap_samples=min_cycle_gap_samples,
        prominence_quantile=main_peak_prominence_quantile,
        prominence_ratio=main_peak_prominence_ratio,
        lockout_samples=main_peak_lockout_samples,
        prominence_threshold_scale=main_peak_prominence_threshold_scale,
    )
    candidates = filter_main_peaks_by_relative_height(
        candidates,
        min_relative_height=main_peak_min_relative_height,
    )
    turning_envelope, turning_point_candidates, turning_points = detect_audio_turning_points(
        waveform=waveform,
        sr=sr,
        main_peaks=candidates,
        config=config,
        source_envelope=envelope,
    )
    return AudioAnalysis(
        sr=sr,
        waveform=waveform,
        filtered=filtered,
        envelope=envelope,
        threshold_hi=threshold_hi,
        threshold_lo=threshold_lo,
        segments=merged_segments,
        candidates=candidates,
        turning_envelope=turning_envelope,
        turning_point_candidates=turning_point_candidates,
        turning_points=turning_points,
    )


def analyze_audio_file(wav_path: str | Path, config: dict[str, float]) -> AudioAnalysis:
    sr, waveform = load_audio(wav_path)
    analysis = analyze_audio_waveform(waveform, sr, config)
    analysis.wav_path = Path(wav_path)
    return analysis
