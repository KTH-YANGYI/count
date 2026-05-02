from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

from .audio_processing import (
    bandpass_filter,
    compute_hilbert_envelope,
    compute_adaptive_thresholds,
    detect_audio_segments,
    extract_audio_from_video,
    filter_main_peaks_by_relative_height,
    load_audio,
    merge_segments,
    pick_audio_main_peaks,
    smooth_envelope,
)
from .config import load_config
from .hdr_export import extract_hlg_sdr_frame, save_hlg_sdr_frame, save_quicklook_srgb_png
from .io_utils import ensure_dir, write_config_snapshot
from .types import (
    AudioScoreSeries,
    MaxStrokeAnalysis,
    MaxStrokeCandidate,
    MaxStrokeEvent,
)
from .visualization import plot_max_stroke_audio_score, plot_max_stroke_windows


MAX_STROKE_EVENT_FIELDS = [
    "event_index",
    "timestamp_sec",
    "frame_index",
    "confidence",
    "confidence_label",
    "detection_type",
    "cycle_index",
    "half_cycle_index",
    "phase_index",
    "phase_label",
    "score",
    "estimated_period_sec",
    "audio_to_frame_offset_sec",
    "active_window_id",
    "candidate_time_sec",
    "threshold",
    "prominence",
    "filled",
    "score_margin",
    "gap_prev_sec",
    "period_error_sec",
    "gap_multiple",
    "expected_missing_periods",
    "gap_anomaly",
    "phase_anomaly",
    "review_required",
    "review_reasons",
    "is_valid_event",
    "validity_reason",
    "visual_quality_score",
    "visual_obstruction_score",
    "rejected_reason",
    "keyframe_path",
    "frame_strip_path",
]


REJECTED_CANDIDATE_FIELDS = [
    "candidate_id",
    "time_s",
    "score",
    "threshold",
    "low_threshold",
    "prominence",
    "width_s",
    "active_window_id",
    "accepted",
    "detection_type",
    "rejected_reason",
]


DEFAULT_MAX_STROKE_CONFIG: dict[str, Any] = {
    "candidate_source": "legacy_main_peak",
    "two_phase_enabled": True,
    "phase_start_index": 1,
    "phase_anchor_time_sec": None,
    "phase_anchor_label": "",
    "phase_anchor_max_distance_sec": 1.0,
    "phase_labels": ("positive", "negative"),
    "phase_confidence_penalty": 0.18,
    "valid_after_sec": 0.0,
    "valid_min_confidence": 0.50,
    "valid_include_segment_restart": True,
    "target_sr": 16000,
    "bandpass_low_hz": 300.0,
    "bandpass_high_hz": 3000.0,
    "high_band_low_hz": 2500.0,
    "high_band_high_hz": 7000.0,
    "frame_ms": 40.0,
    "hop_ms": 20.0,
    "threshold_window_sec": 8.0,
    "threshold_k": 3.2,
    "low_threshold_k": 1.4,
    "global_threshold_quantile": 0.96,
    "low_global_threshold_quantile": 0.78,
    "score_smooth_ms": 80.0,
    "min_peak_distance_sec": 1.30,
    "prominence": 2.0,
    "low_prominence": 1.0,
    "idle_gap_sec": 5.0,
    "run_split_gap_sec": 0.0,
    "min_events_per_active_window": 2,
    "min_periodic_run_events": 3,
    "min_periodic_gap_fraction": 0.60,
    "reject_isolated_runs": True,
    "keep_isolated_high_confidence_events": True,
    "isolated_min_score_margin": 0.75,
    "period_min_sec": 1.45,
    "period_max_sec": 2.65,
    "default_period_sec": 1.96,
    "period_tolerance": 0.35,
    "fill_search_sec": 0.35,
    "max_missing_periods_to_fill": 3,
    "fill_min_score_margin": -0.05,
    "allow_predicted_fill_without_peak": False,
    "audio_to_frame_offset_sec": 0.0,
    "start_margin_sec": 1.0,
    "end_margin_sec": 1.0,
    "contact_sheet_columns": 8,
    "contact_sheet_thumb_width": 220,
    "keyframe_export_mode": "opencv",
    "hlg_sdr_percentile": 99.8,
    "hlg_sdr_exposure": 1.0,
    "quicklook_render_size": 1920,
    "legacy_envelope_smooth_ms": 20.0,
    "legacy_baseline_window_sec": 1.0,
    "legacy_high_k": 5.0,
    "legacy_low_k": 2.5,
    "legacy_merge_gap_ms": 80.0,
    "legacy_min_event_ms": 10.0,
    "legacy_max_event_ms": 400.0,
    "legacy_min_cycle_gap_ms": 350.0,
    "legacy_peak_lockout_ms": 1300.0,
    "legacy_prominence_quantile": 0.80,
    "legacy_prominence_ratio": 0.45,
    "legacy_prominence_threshold_scale": 0.85,
    "legacy_min_relative_height": 0.50,
}


@dataclass(slots=True)
class _PeakRow:
    frame_index: int
    time_s: float
    score: float
    threshold: float
    low_threshold: float
    prominence: float
    width_s: float


def _merged_config(config: dict[str, Any]) -> dict[str, Any]:
    merged = dict(DEFAULT_MAX_STROKE_CONFIG)
    merged.update(config or {})
    return merged


def load_max_stroke_config(config_path: str | Path) -> dict[str, Any]:
    loaded = load_config(config_path)
    config = dict(loaded.get("max_stroke", {}))
    audio_config = loaded.get("audio", {})
    if "target_sr" not in config and isinstance(audio_config, dict):
        config["target_sr"] = int(audio_config.get("target_sr", DEFAULT_MAX_STROKE_CONFIG["target_sr"]))
    return _merged_config(config)


def natural_sort_key(path: Path) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def iter_video_files(video_dir: str | Path) -> list[Path]:
    root = Path(video_dir)
    suffixes = {".mp4", ".mov", ".m4v"}
    return sorted(
        [
            path
            for path in root.iterdir()
            if path.is_file()
            and not path.name.startswith("._")
            and path.suffix.lower() in suffixes
        ],
        key=natural_sort_key,
    )


def read_video_metadata(video_path: str | Path) -> tuple[float, int, float, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    duration = 0.0 if fps <= 0.0 else frame_count / fps
    return fps, frame_count, duration, width, height


def _frame_starts(sample_count: int, frame_len: int, hop_len: int) -> np.ndarray:
    if sample_count <= 0:
        return np.zeros(0, dtype=np.int64)
    if sample_count < frame_len:
        return np.array([0], dtype=np.int64)
    return np.arange(0, sample_count - frame_len + 1, hop_len, dtype=np.int64)


def _pad_for_frames(values: np.ndarray, frame_len: int) -> np.ndarray:
    if values.size >= frame_len:
        return values.astype(np.float32, copy=False)
    return np.pad(values.astype(np.float32, copy=False), (0, frame_len - values.size), mode="edge")


def _frame_mean(values: np.ndarray, starts: np.ndarray, frame_len: int) -> np.ndarray:
    if starts.size == 0:
        return np.zeros(0, dtype=np.float32)
    values = _pad_for_frames(values, frame_len)
    cumsum = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    ends = starts + frame_len
    return ((cumsum[ends] - cumsum[starts]) / frame_len).astype(np.float32)


def _spectral_flux(
    values: np.ndarray,
    starts: np.ndarray,
    frame_len: int,
    chunk_frames: int = 2048,
) -> np.ndarray:
    if starts.size == 0:
        return np.zeros(0, dtype=np.float32)
    values = _pad_for_frames(values, frame_len)
    window = np.hanning(frame_len).astype(np.float32)
    flux = np.zeros(starts.size, dtype=np.float32)
    previous: np.ndarray | None = None
    frame_offsets = np.arange(frame_len, dtype=np.int64)

    for start in range(0, starts.size, chunk_frames):
        end = min(starts.size, start + chunk_frames)
        indices = starts[start:end, None] + frame_offsets[None, :]
        frames = values[indices] * window[None, :]
        magnitude = np.log1p(np.abs(np.fft.rfft(frames, axis=1))).astype(np.float32)
        if previous is not None:
            flux[start] = float(np.maximum(magnitude[0] - previous, 0.0).sum())
        if magnitude.shape[0] > 1:
            diffs = np.maximum(magnitude[1:] - magnitude[:-1], 0.0)
            flux[start + 1 : end] = diffs.sum(axis=1)
        previous = magnitude[-1]
    return flux


def _robust_z(values: np.ndarray, frame_rate: float, window_sec: float) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    window = max(3, int(round(frame_rate * window_sec)))
    if window % 2 == 0:
        window += 1
    baseline = median_filter(values, size=window, mode="nearest")
    mad = 1.4826 * median_filter(np.abs(values - baseline), size=window, mode="nearest")
    z = (values - baseline) / (mad + 1e-6)
    return np.maximum(z, 0.0).astype(np.float32)


def _smooth_frames(values: np.ndarray, frame_rate: float, smooth_ms: float) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    window = max(1, int(round(frame_rate * smooth_ms / 1000.0)))
    return uniform_filter1d(values, size=window, mode="nearest").astype(np.float32)


def build_audio_score_series(
    waveform: np.ndarray,
    sr: int,
    config: dict[str, Any],
) -> AudioScoreSeries:
    config = _merged_config(config)
    frame_len = max(8, int(round(sr * float(config["frame_ms"]) / 1000.0)))
    hop_len = max(1, int(round(sr * float(config["hop_ms"]) / 1000.0)))
    starts = _frame_starts(waveform.size, frame_len, hop_len)
    frame_rate = sr / hop_len
    time_s = ((starts + frame_len / 2.0) / sr).astype(np.float32)

    target = bandpass_filter(
        waveform,
        sr,
        float(config["bandpass_low_hz"]),
        float(config["bandpass_high_hz"]),
    )
    high = bandpass_filter(
        waveform,
        sr,
        float(config["high_band_low_hz"]),
        float(config["high_band_high_hz"]),
    )
    envelope = compute_hilbert_envelope(target)
    high_envelope = compute_hilbert_envelope(high)

    target_energy = _frame_mean(np.square(target), starts, frame_len)
    full_energy = _frame_mean(np.square(waveform.astype(np.float32)), starts, frame_len)
    rms = np.sqrt(np.maximum(target_energy, 0.0)).astype(np.float32)
    envelope_mean = _frame_mean(envelope, starts, frame_len)
    high_mean = _frame_mean(high_envelope, starts, frame_len)
    target_ratio = target_energy / (full_energy + 1e-8)
    flux = _spectral_flux(target, starts, frame_len)

    window_sec = float(config["threshold_window_sec"])
    envelope_z = _robust_z(envelope_mean, frame_rate, window_sec)
    rms_z = _robust_z(rms, frame_rate, window_sec)
    flux_z = _robust_z(flux, frame_rate, window_sec)
    high_band_z = _robust_z(high_mean, frame_rate, window_sec)
    target_ratio_z = _robust_z(target_ratio, frame_rate, window_sec)

    score = (
        0.30 * rms_z
        + 0.25 * envelope_z
        + 0.25 * flux_z
        + 0.15 * high_band_z
        + 0.05 * target_ratio_z
    ).astype(np.float32)
    score = _smooth_frames(score, frame_rate, float(config["score_smooth_ms"]))

    window = max(3, int(round(frame_rate * window_sec)))
    if window % 2 == 0:
        window += 1
    local = median_filter(score, size=window, mode="nearest")
    mad = 1.4826 * median_filter(np.abs(score - local), size=window, mode="nearest")
    threshold = local + float(config["threshold_k"]) * (mad + 1e-6)
    low_threshold = local + float(config["low_threshold_k"]) * (mad + 1e-6)
    if score.size:
        threshold = np.maximum(
            threshold,
            float(np.quantile(score, float(config["global_threshold_quantile"]))),
        )
        low_threshold = np.maximum(
            low_threshold,
            float(np.quantile(score, float(config["low_global_threshold_quantile"]))),
        )
    return AudioScoreSeries(
        time_s=time_s,
        score=score.astype(np.float32),
        threshold=threshold.astype(np.float32),
        low_threshold=low_threshold.astype(np.float32),
        envelope_z=envelope_z,
        rms_z=rms_z,
        flux_z=flux_z,
        high_band_z=high_band_z,
        target_ratio_z=target_ratio_z,
    )


def _find_peak_rows(
    series: AudioScoreSeries,
    min_distance_sec: float,
    prominence: float,
    use_low_threshold: bool = False,
) -> list[_PeakRow]:
    if series.score.size == 0:
        return []
    frame_step_s = _frame_step_sec(series)
    distance = max(1, int(round(min_distance_sec / frame_step_s)))
    threshold = series.low_threshold if use_low_threshold else series.threshold
    peaks, properties = signal.find_peaks(
        series.score,
        height=threshold,
        distance=distance,
        prominence=float(prominence),
    )
    if peaks.size == 0:
        return []
    widths = signal.peak_widths(series.score, peaks, rel_height=0.5)[0] * frame_step_s
    prominences = np.asarray(properties.get("prominences", np.zeros(peaks.size)), dtype=np.float32)
    rows: list[_PeakRow] = []
    for idx, peak in enumerate(peaks.tolist()):
        rows.append(
            _PeakRow(
                frame_index=int(peak),
                time_s=float(series.time_s[peak]),
                score=float(series.score[peak]),
                threshold=float(series.threshold[peak]),
                low_threshold=float(series.low_threshold[peak]),
                prominence=float(prominences[idx]),
                width_s=float(widths[idx]),
            )
        )
    return rows


def _legacy_main_peak_rows(
    waveform: np.ndarray,
    sr: int,
    series: AudioScoreSeries,
    config: dict[str, Any],
) -> list[_PeakRow]:
    if waveform.size == 0 or series.score.size == 0:
        return []
    filtered = bandpass_filter(
        waveform,
        sr,
        float(config["bandpass_low_hz"]),
        float(config["bandpass_high_hz"]),
    )
    envelope = compute_hilbert_envelope(filtered)
    envelope = smooth_envelope(envelope, sr, float(config["legacy_envelope_smooth_ms"]))
    threshold_hi, threshold_lo = compute_adaptive_thresholds(
        envelope,
        sr,
        float(config["legacy_baseline_window_sec"]),
        float(config["legacy_high_k"]),
        float(config["legacy_low_k"]),
    )
    min_event_samples = max(1, int(round(sr * float(config["legacy_min_event_ms"]) / 1000.0)))
    max_event_samples = int(round(sr * float(config["legacy_max_event_ms"]) / 1000.0))
    merge_gap_samples = int(round(sr * float(config["legacy_merge_gap_ms"]) / 1000.0))
    min_cycle_gap_samples = int(round(sr * float(config["legacy_min_cycle_gap_ms"]) / 1000.0))
    lockout_samples = int(round(sr * float(config["legacy_peak_lockout_ms"]) / 1000.0))

    segments = detect_audio_segments(
        envelope,
        threshold_hi,
        threshold_lo,
        min_event_samples=min_event_samples,
        max_event_samples=max_event_samples,
    )
    candidates = pick_audio_main_peaks(
        envelope,
        merge_segments(segments, merge_gap_samples),
        sr,
        min_cycle_gap_samples=min_cycle_gap_samples,
        prominence_quantile=float(config["legacy_prominence_quantile"]),
        prominence_ratio=float(config["legacy_prominence_ratio"]),
        lockout_samples=lockout_samples,
        prominence_threshold_scale=float(config["legacy_prominence_threshold_scale"]),
    )
    candidates = filter_main_peaks_by_relative_height(
        candidates,
        min_relative_height=float(config["legacy_min_relative_height"]),
    )

    rows: list[_PeakRow] = []
    for candidate in candidates:
        score_idx = int(np.argmin(np.abs(series.time_s - candidate.peak_time_s)))
        rows.append(
            _PeakRow(
                frame_index=score_idx,
                time_s=float(candidate.peak_time_s),
                score=float(series.score[score_idx]),
                threshold=float(series.threshold[score_idx]),
                low_threshold=float(series.low_threshold[score_idx]),
                prominence=max(float(candidate.peak_value), float(series.score[score_idx] - series.threshold[score_idx])),
                width_s=max(0.0, float(candidate.end_time_s - candidate.start_time_s)),
            )
        )
    return rows


def _frame_step_sec(series: AudioScoreSeries) -> float:
    if series.time_s.size < 2:
        return 0.02
    return float(np.median(np.diff(series.time_s)))


def _score_margin(score: float, threshold: float) -> float:
    return (float(score) - float(threshold)) / (abs(float(threshold)) + 1e-6)


def _confidence_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"


def _phase_labels(config: dict[str, Any]) -> tuple[str, str]:
    raw = config.get("phase_labels", ("positive", "negative"))
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        parts = [str(part).strip() for part in raw if str(part).strip()]
    if len(parts) < 2:
        return "positive", "negative"
    return parts[0], parts[1]


def _phase_anchor(config: dict[str, Any]) -> tuple[float, int, float] | None:
    raw_time = config.get("phase_anchor_time_sec")
    if raw_time in (None, ""):
        return None
    try:
        anchor_time = float(raw_time)
    except (TypeError, ValueError):
        return None
    labels = _phase_labels(config)
    raw_label = str(config.get("phase_anchor_label", "")).strip().lower()
    if raw_label:
        label_lookup = {label.lower(): idx for idx, label in enumerate(labels)}
        if raw_label not in label_lookup:
            return None
        phase_index = label_lookup[raw_label]
    else:
        phase_index = int(config.get("phase_start_index", 0)) % 2
    max_distance = max(0.0, float(config.get("phase_anchor_max_distance_sec", 1.0)))
    return anchor_time, phase_index, max_distance


def _half_indices_from_anchor(
    window_events: list[MaxStrokeEvent],
    anchor_position: int,
    anchor_phase_index: int,
    half_period: float,
) -> list[int]:
    increments = [0]
    for previous, event in zip(window_events, window_events[1:]):
        period = max(event.estimated_period_sec, previous.estimated_period_sec, half_period, 1e-6)
        gap = event.candidate_time_sec - previous.candidate_time_sec
        increments.append(max(1, int(round(gap / period))))

    half_indices = [0 for _ in window_events]
    half_indices[anchor_position] = int(anchor_phase_index)
    for idx in range(anchor_position - 1, -1, -1):
        half_indices[idx] = half_indices[idx + 1] - increments[idx + 1]
    for idx in range(anchor_position + 1, len(window_events)):
        half_indices[idx] = half_indices[idx - 1] + increments[idx]

    min_half_index = min(half_indices)
    if min_half_index < 0:
        # Preserve parity while keeping cycle indices positive for reporting.
        half_indices = [value + 2 * int(math.ceil(abs(min_half_index) / 2.0)) for value in half_indices]
    return half_indices


def _assign_two_phase_fields(events: list[MaxStrokeEvent], config: dict[str, Any]) -> None:
    if not bool(config.get("two_phase_enabled", True)):
        return
    labels = _phase_labels(config)
    start_phase = int(config.get("phase_start_index", 0)) % 2
    half_period = max(float(config["default_period_sec"]), 1e-6)
    tolerance = max(0.05, float(config["period_tolerance"]) * half_period)
    penalty = max(0.0, min(1.0, float(config.get("phase_confidence_penalty", 0.18))))
    anchor = _phase_anchor(config)

    for active_window_id in sorted({event.active_window_id for event in events}):
        window_events = sorted(
            [event for event in events if event.active_window_id == active_window_id],
            key=lambda item: item.candidate_time_sec,
        )
        if not window_events:
            continue
        anchored_half_indices: list[int] | None = None
        if anchor is not None:
            anchor_time, anchor_phase_index, max_distance = anchor
            anchor_position = min(
                range(len(window_events)),
                key=lambda idx: abs(window_events[idx].candidate_time_sec - anchor_time),
            )
            if abs(window_events[anchor_position].candidate_time_sec - anchor_time) <= max_distance:
                anchored_half_indices = _half_indices_from_anchor(
                    window_events,
                    anchor_position,
                    anchor_phase_index,
                    half_period,
                )
        half_index = start_phase
        previous: MaxStrokeEvent | None = None
        for event_position, event in enumerate(window_events):
            existing_reasons = event.review_reasons
            event.phase_anomaly = ""
            if previous is not None:
                period = max(event.estimated_period_sec, previous.estimated_period_sec, half_period, 1e-6)
                gap = event.candidate_time_sec - previous.candidate_time_sec
                step_count = max(1, int(round(gap / period)))
                period_error = abs(gap - step_count * period)
                if anchored_half_indices is None:
                    half_index += step_count
                if period_error > tolerance:
                    event.phase_anomaly = "irregular_half_cycle_gap"
                    if event.phase_anomaly not in existing_reasons:
                        event.confidence = max(0.0, event.confidence - penalty)
                elif step_count > 1:
                    event.phase_anomaly = "missing_half_cycle_phase_gap"
                    if event.phase_anomaly not in existing_reasons:
                        event.confidence = max(0.0, event.confidence - penalty * 0.5)
            if anchored_half_indices is not None:
                half_index = anchored_half_indices[event_position]
            event.half_cycle_index = half_index
            event.phase_index = half_index % 2
            event.phase_label = labels[event.phase_index]
            event.cycle_index = half_index // 2 + 1
            event.confidence_label = _confidence_label(event.confidence)
            if event.phase_anomaly:
                event.review_required = True
                event.review_reasons = _append_review_reason(event.review_reasons, event.phase_anomaly)
            previous = event


def _event_confidence(
    peak: _PeakRow,
    period: float,
    gap_prev: float | None,
    filled: bool,
    config: dict[str, Any],
) -> tuple[float, float | None]:
    denominator = max(peak.threshold - peak.low_threshold, 1e-6)
    score_conf = np.clip((peak.score - peak.low_threshold) / denominator, 0.0, 1.2) / 1.2
    period_error: float | None = None
    period_conf = 0.85
    if gap_prev is not None and period > 0.0:
        nearest_multiple = max(1, int(round(gap_prev / period)))
        period_error = abs(gap_prev - nearest_multiple * period)
        tolerance = max(0.05, float(config["period_tolerance"]) * period)
        period_conf = 1.0 - min(period_error / tolerance, 1.0)
    confidence = float(0.70 * score_conf + 0.30 * period_conf)
    if filled:
        confidence = min(confidence, 0.65)
    return max(0.0, min(1.0, confidence)), period_error


def _estimate_period(peaks: list[_PeakRow], config: dict[str, Any]) -> float:
    if len(peaks) <= 1:
        return float(config["default_period_sec"])
    times = np.asarray([peak.time_s for peak in peaks], dtype=np.float32)
    gaps = np.diff(times)
    usable = gaps[
        (gaps >= float(config["period_min_sec"]))
        & (gaps <= float(config["period_max_sec"]))
    ]
    if usable.size == 0:
        return float(config["default_period_sec"])
    return float(np.median(usable))


def _make_candidate(candidate_id: int, peak: _PeakRow, active_window_id: int) -> MaxStrokeCandidate:
    return MaxStrokeCandidate(
        candidate_id=candidate_id,
        time_s=peak.time_s,
        score=peak.score,
        threshold=peak.threshold,
        low_threshold=peak.low_threshold,
        prominence=peak.prominence,
        width_s=peak.width_s,
        active_window_id=active_window_id,
    )


def _make_event(
    peak: _PeakRow,
    event_index: int,
    fps: float,
    video_duration_sec: float,
    period: float,
    active_window_id: int,
    gap_prev: float | None,
    filled: bool,
    detection_type: str,
    config: dict[str, Any],
) -> MaxStrokeEvent:
    offset = float(config["audio_to_frame_offset_sec"])
    timestamp = max(0.0, min(float(peak.time_s) + offset, max(0.0, video_duration_sec)))
    frame_index = max(0, int(round(timestamp * fps)))
    max_frame_index = max(0, int(math.ceil(video_duration_sec * fps)) - 1)
    frame_index = min(frame_index, max_frame_index)
    confidence, period_error = _event_confidence(peak, period, gap_prev, filled, config)
    return MaxStrokeEvent(
        event_index=event_index,
        timestamp_sec=timestamp,
        frame_index=frame_index,
        confidence=confidence,
        confidence_label=_confidence_label(confidence),
        detection_type=detection_type,
        score=peak.score,
        estimated_period_sec=period,
        audio_to_frame_offset_sec=offset,
        active_window_id=active_window_id,
        candidate_time_sec=peak.time_s,
        threshold=peak.threshold,
        prominence=peak.prominence,
        filled=filled,
        score_margin=_score_margin(peak.score, peak.threshold),
        gap_prev_sec=gap_prev,
        period_error_sec=period_error,
    )


def _finalize_event_review_fields(events: list[MaxStrokeEvent], config: dict[str, Any]) -> None:
    _assign_two_phase_fields(events, config)
    previous: MaxStrokeEvent | None = None
    for event in events:
        reasons: list[str] = []
        if previous is not None:
            gap = event.candidate_time_sec - previous.candidate_time_sec
            event.gap_prev_sec = gap
            period = max(event.estimated_period_sec, 1e-6)
            event.gap_multiple = gap / period
            nearest_multiple = max(1, int(round(event.gap_multiple)))
            event.expected_missing_periods = max(0, nearest_multiple - 1)
            is_new_pattern_segment = event.active_window_id != previous.active_window_id
            if is_new_pattern_segment:
                event.gap_anomaly = "segment_restart"
            elif gap < float(config["period_min_sec"]):
                event.gap_anomaly = "short_gap"
            elif gap > float(config["idle_gap_sec"]):
                event.gap_anomaly = "pause_or_restart"
            elif gap > period * (1.0 + float(config["period_tolerance"])):
                event.gap_anomaly = "long_gap_possible_miss"
            else:
                event.gap_anomaly = ""
        if event.confidence_label == "low":
            reasons.append("low_confidence")
        if event.detection_type in {"inferred", "detected_isolated"}:
            reasons.append(event.detection_type)
        if event.gap_anomaly and event.gap_anomaly != "segment_restart":
            reasons.append(event.gap_anomaly)
        if event.phase_anomaly:
            reasons.append(event.phase_anomaly)
        event.review_required = bool(reasons)
        event.review_reasons = ";".join(reasons)
        previous = event
    _mark_valid_events(events, config)


def _mark_valid_events(events: list[MaxStrokeEvent], config: dict[str, Any]) -> None:
    min_confidence = float(config.get("valid_min_confidence", 0.50))
    include_segment_restart = bool(config.get("valid_include_segment_restart", True))
    for event in events:
        reasons: list[str] = []
        if event.review_required:
            reasons.append("review_required")
        if event.detection_type != "detected":
            reasons.append(event.detection_type)
        if event.gap_anomaly and not (include_segment_restart and event.gap_anomaly == "segment_restart"):
            reasons.append(event.gap_anomaly)
        if event.phase_anomaly:
            reasons.append(event.phase_anomaly)
        if event.confidence < min_confidence:
            reasons.append("below_valid_confidence")
        event.is_valid_event = not reasons
        event.validity_reason = "valid" if event.is_valid_event else ";".join(reasons)


def _apply_visual_quality_scores(
    events: list[MaxStrokeEvent],
    keyframe_paths: dict[int, Path],
) -> None:
    for event in events:
        path = keyframe_paths.get(event.event_index)
        frame = cv2.imread(str(path)) if path is not None else None
        if frame is None:
            event.visual_quality_score = 0.0
            event.visual_obstruction_score = 1.0
            event.review_required = True
            event.review_reasons = _append_review_reason(event.review_reasons, "missing_keyframe")
            continue
        quality, obstruction = assess_frame_quality(frame)
        event.visual_quality_score = quality
        event.visual_obstruction_score = obstruction
        if obstruction >= 0.65:
            event.review_required = True
            event.review_reasons = _append_review_reason(event.review_reasons, "possible_occlusion")
        if quality <= 0.25:
            event.review_required = True
            event.review_reasons = _append_review_reason(event.review_reasons, "low_visual_quality")


def _append_review_reason(existing: str, reason: str) -> str:
    reasons = [item for item in existing.split(";") if item]
    if reason not in reasons:
        reasons.append(reason)
    return ";".join(reasons)


def assess_frame_quality(frame: np.ndarray) -> tuple[float, float]:
    height, width = frame.shape[:2]
    x1, x2 = int(width * 0.08), int(width * 0.82)
    y1, y2 = int(height * 0.02), int(height * 0.96)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0, 1.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    blue_glove = ((hue >= 85) & (hue <= 135) & (sat >= 35) & (val >= 45)).mean()
    obstruction = float(min(1.0, blue_glove * 20.0))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur_score = float(min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 180.0))
    quality = float(max(0.0, min(1.0, 0.75 * (1.0 - obstruction) + 0.25 * blur_score)))
    return quality, obstruction


def _split_active_windows(peaks: list[_PeakRow], idle_gap_sec: float) -> list[list[_PeakRow]]:
    windows: list[list[_PeakRow]] = []
    for peak in peaks:
        if not windows or peak.time_s - windows[-1][-1].time_s > idle_gap_sec:
            windows.append([peak])
        else:
            windows[-1].append(peak)
    return windows


def _run_split_gap(period: float, config: dict[str, Any]) -> float:
    configured = config.get("run_split_gap_sec", 0.0)
    if configured in (None, ""):
        return math.inf
    gap = float(configured)
    if gap < 0.0:
        return math.inf
    if gap > 0.0:
        return gap
    return max(
        float(config["period_max_sec"]),
        period * (1.0 + float(config["period_tolerance"])),
    )


def _gap_has_low_peak_support(
    low_peaks: list[_PeakRow],
    previous: _PeakRow,
    current: _PeakRow,
    period: float,
    config: dict[str, Any],
) -> bool:
    if not low_peaks or period <= 0.0:
        return False
    missing_periods = max(0, int(round((current.time_s - previous.time_s) / period)) - 1)
    if missing_periods <= 0 or missing_periods > int(config["max_missing_periods_to_fill"]):
        return False
    search_sec = float(config["fill_search_sec"])
    for missing_idx in range(1, missing_periods + 1):
        expected_time = previous.time_s + missing_idx * period
        if any(abs(peak.time_s - expected_time) <= search_sec for peak in low_peaks):
            return True
    return False


def _split_periodic_runs(
    windows: list[list[_PeakRow]],
    low_peaks: list[_PeakRow],
    config: dict[str, Any],
) -> list[list[_PeakRow]]:
    runs: list[list[_PeakRow]] = []
    for window in windows:
        if len(window) <= 1:
            runs.append(window)
            continue
        period = _estimate_period(window, config)
        split_gap = _run_split_gap(period, config)
        current = [window[0]]
        for peak in window[1:]:
            previous = current[-1]
            gap = peak.time_s - previous.time_s
            should_split = gap > split_gap and not _gap_has_low_peak_support(
                low_peaks,
                previous,
                peak,
                period,
                config,
            )
            if should_split:
                runs.append(current)
                current = [peak]
            else:
                current.append(peak)
        runs.append(current)
    return runs


def _periodic_gap_fraction(peaks: list[_PeakRow], period: float, config: dict[str, Any]) -> float:
    if len(peaks) <= 1:
        return 0.0
    tolerance = max(0.05, float(config["period_tolerance"]) * max(period, 1e-6))
    good = 0
    gaps = np.diff(np.asarray([peak.time_s for peak in peaks], dtype=np.float32))
    for gap in gaps:
        if (
            float(config["period_min_sec"]) <= float(gap) <= float(config["period_max_sec"])
            and abs(float(gap) - period) <= tolerance
        ):
            good += 1
    return good / max(1, gaps.size)


def _run_rejection_reason(peaks: list[_PeakRow], period: float, config: dict[str, Any]) -> str:
    min_periodic_events = int(config.get("min_periodic_run_events", config["min_events_per_active_window"]))
    if len(peaks) <= 1 and bool(config.get("reject_isolated_runs", True)):
        return "isolated_active_window"
    if len(peaks) <= 1:
        return ""
    if len(peaks) < min_periodic_events:
        return "short_periodic_run"
    if len(peaks) <= 2:
        return ""
    fraction = _periodic_gap_fraction(peaks, period, config)
    if fraction < float(config.get("min_periodic_gap_fraction", 0.60)):
        return "irregular_periodic_run"
    return ""


def _find_fill_peak(
    low_peaks: list[_PeakRow],
    expected_time: float,
    search_sec: float,
    used_low_indices: set[int],
) -> tuple[int | None, _PeakRow | None]:
    best_idx: int | None = None
    best_peak: _PeakRow | None = None
    best_key: tuple[float, float] | None = None
    for idx, peak in enumerate(low_peaks):
        if idx in used_low_indices:
            continue
        error = abs(peak.time_s - expected_time)
        if error > search_sec:
            continue
        key = (-peak.score, error)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = idx
            best_peak = peak
    return best_idx, best_peak


def detect_max_stroke_events_from_audio(
    waveform: np.ndarray,
    sr: int,
    fps: float,
    video_duration_sec: float,
    config: dict[str, Any],
) -> MaxStrokeAnalysis:
    config = _merged_config(config)
    series = build_audio_score_series(waveform, sr, config)
    if str(config.get("candidate_source", "legacy_main_peak")) == "legacy_main_peak":
        high_peaks = _legacy_main_peak_rows(waveform, sr, series, config)
    else:
        high_peaks = _find_peak_rows(
            series,
            min_distance_sec=float(config["min_peak_distance_sec"]),
            prominence=float(config["prominence"]),
        )
    low_peaks = _find_peak_rows(
        series,
        min_distance_sec=float(config["min_peak_distance_sec"]) * 0.70,
        prominence=float(config["low_prominence"]),
        use_low_threshold=True,
    )

    start_margin = max(float(config["start_margin_sec"]), float(config.get("valid_after_sec", 0.0)))
    end_margin = float(config["end_margin_sec"])
    high_peaks = [
        peak
        for peak in high_peaks
        if start_margin <= peak.time_s <= max(start_margin, video_duration_sec - end_margin)
    ]
    low_peaks = [
        peak
        for peak in low_peaks
        if start_margin <= peak.time_s <= max(start_margin, video_duration_sec - end_margin)
    ]

    events: list[MaxStrokeEvent] = []
    candidates: list[MaxStrokeCandidate] = []
    candidate_by_time: dict[float, MaxStrokeCandidate] = {}
    used_low_indices: set[int] = set()
    active_windows = _split_periodic_runs(
        _split_active_windows(high_peaks, float(config["idle_gap_sec"])),
        low_peaks,
        config,
    )
    global_period = _estimate_period(high_peaks, config)
    event_index = 1

    for active_window_id, window_peaks in enumerate(active_windows, start=1):
        period = _estimate_period(window_peaks, config)
        for peak in window_peaks:
            candidate = _make_candidate(len(candidates) + 1, peak, active_window_id)
            candidates.append(candidate)
            candidate_by_time[round(peak.time_s, 6)] = candidate

        run_rejection_reason = _run_rejection_reason(window_peaks, period, config)
        if run_rejection_reason:
            for peak in window_peaks:
                candidate = candidate_by_time[round(peak.time_s, 6)]
                candidate.rejected_reason = run_rejection_reason
            continue

        if len(window_peaks) < int(config["min_events_per_active_window"]):
            peak = window_peaks[0]
            candidate = candidate_by_time[round(peak.time_s, 6)]
            margin = _score_margin(peak.score, peak.threshold)
            if bool(config["keep_isolated_high_confidence_events"]) and margin >= float(
                config["isolated_min_score_margin"]
            ):
                event = _make_event(
                    peak,
                    event_index,
                    fps,
                    video_duration_sec,
                    period,
                    active_window_id,
                    None,
                    False,
                    "detected_isolated",
                    config,
                )
                events.append(event)
                candidate.accepted = True
                candidate.detection_type = event.detection_type
                event_index += 1
            else:
                candidate.rejected_reason = "isolated_active_window"
            continue

        previous_peak: _PeakRow | None = None
        for peak in window_peaks:
            candidate = candidate_by_time[round(peak.time_s, 6)]
            if previous_peak is not None:
                gap = peak.time_s - previous_peak.time_s
                missing_periods = int(round(gap / period)) - 1 if period > 0 else 0
                if (
                    missing_periods > 0
                    and missing_periods <= int(config["max_missing_periods_to_fill"])
                    and gap <= float(config["idle_gap_sec"])
                ):
                    for missing_idx in range(1, missing_periods + 1):
                        expected_time = previous_peak.time_s + missing_idx * period
                        low_idx, fill_peak = _find_fill_peak(
                            low_peaks,
                            expected_time,
                            float(config["fill_search_sec"]),
                            used_low_indices,
                        )
                        if fill_peak is None and bool(config["allow_predicted_fill_without_peak"]):
                            fill_peak = _PeakRow(
                                frame_index=int(np.argmin(np.abs(series.time_s - expected_time))),
                                time_s=expected_time,
                                score=0.0,
                                threshold=0.0,
                                low_threshold=0.0,
                                prominence=0.0,
                                width_s=0.0,
                            )
                        if fill_peak is None:
                            continue
                        if _score_margin(fill_peak.score, fill_peak.threshold) < float(
                            config["fill_min_score_margin"]
                        ):
                            continue
                        if low_idx is not None:
                            used_low_indices.add(low_idx)
                        fill_gap = fill_peak.time_s - events[-1].candidate_time_sec if events else None
                        fill_event = _make_event(
                            fill_peak,
                            event_index,
                            fps,
                            video_duration_sec,
                            period,
                            active_window_id,
                            fill_gap,
                            True,
                            "inferred",
                            config,
                        )
                        events.append(fill_event)
                        fill_candidate = _make_candidate(len(candidates) + 1, fill_peak, active_window_id)
                        fill_candidate.accepted = True
                        fill_candidate.detection_type = "inferred"
                        candidates.append(fill_candidate)
                        event_index += 1

            gap_prev = None if previous_peak is None else peak.time_s - events[-1].candidate_time_sec
            if gap_prev is not None and gap_prev < float(config["period_min_sec"]):
                candidate.rejected_reason = "too_close_to_previous_event"
                continue
            event = _make_event(
                peak,
                event_index,
                fps,
                video_duration_sec,
                period,
                active_window_id,
                gap_prev,
                False,
                "detected",
                config,
            )
            events.append(event)
            candidate.accepted = True
            candidate.detection_type = "detected"
            event_index += 1
            previous_peak = peak

    used_times = {round(event.candidate_time_sec, 6) for event in events}
    for candidate in candidates:
        if candidate.accepted:
            continue
        if not candidate.rejected_reason:
            if round(candidate.time_s, 6) in used_times:
                candidate.rejected_reason = ""
            else:
                candidate.rejected_reason = "period_or_window_filter"

    events.sort(key=lambda item: item.timestamp_sec)
    for idx, event in enumerate(events, start=1):
        event.event_index = idx
    _assign_two_phase_fields(events, config)

    rejected = [candidate for candidate in candidates if not candidate.accepted]
    return MaxStrokeAnalysis(
        events=events,
        candidates=candidates,
        rejected_candidates=rejected,
        score_series=series,
        fps=fps,
        audio_sr=sr,
        video_duration_sec=video_duration_sec,
        estimated_period_sec=global_period,
    )


def _event_rows(
    events: list[MaxStrokeEvent],
    keyframe_paths: dict[int, Path] | None = None,
    frame_strip_paths: dict[int, Path] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    keyframe_paths = keyframe_paths or {}
    frame_strip_paths = frame_strip_paths or {}
    for event in events:
        rows.append(
            {
                "event_index": event.event_index,
                "timestamp_sec": round(event.timestamp_sec, 6),
                "frame_index": event.frame_index,
                "confidence": round(event.confidence, 6),
                "confidence_label": event.confidence_label,
                "detection_type": event.detection_type,
                "cycle_index": event.cycle_index,
                "half_cycle_index": event.half_cycle_index,
                "phase_index": event.phase_index,
                "phase_label": event.phase_label,
                "score": round(event.score, 6),
                "estimated_period_sec": round(event.estimated_period_sec, 6),
                "audio_to_frame_offset_sec": round(event.audio_to_frame_offset_sec, 6),
                "active_window_id": event.active_window_id,
                "candidate_time_sec": round(event.candidate_time_sec, 6),
                "threshold": round(event.threshold, 6),
                "prominence": round(event.prominence, 6),
                "filled": event.filled,
                "score_margin": round(event.score_margin, 6),
                "gap_prev_sec": "" if event.gap_prev_sec is None else round(event.gap_prev_sec, 6),
                "period_error_sec": "" if event.period_error_sec is None else round(event.period_error_sec, 6),
                "gap_multiple": "" if event.gap_multiple is None else round(event.gap_multiple, 6),
                "expected_missing_periods": event.expected_missing_periods,
                "gap_anomaly": event.gap_anomaly,
                "phase_anomaly": event.phase_anomaly,
                "review_required": event.review_required,
                "review_reasons": event.review_reasons,
                "is_valid_event": event.is_valid_event,
                "validity_reason": event.validity_reason,
                "visual_quality_score": round(event.visual_quality_score, 6),
                "visual_obstruction_score": round(event.visual_obstruction_score, 6),
                "rejected_reason": event.rejected_reason,
                "keyframe_path": str(keyframe_paths.get(event.event_index, "")),
                "frame_strip_path": str(frame_strip_paths.get(event.event_index, "")),
            }
        )
    return rows


def _candidate_rows(candidates: list[MaxStrokeCandidate]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "time_s": round(candidate.time_s, 6),
                "score": round(candidate.score, 6),
                "threshold": round(candidate.threshold, 6),
                "low_threshold": round(candidate.low_threshold, 6),
                "prominence": round(candidate.prominence, 6),
                "width_s": round(candidate.width_s, 6),
                "active_window_id": candidate.active_window_id,
                "accepted": candidate.accepted,
                "detection_type": candidate.detection_type,
                "rejected_reason": candidate.rejected_reason,
            }
        )
    return rows


def _write_csv(path: str | Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_keyframes(
    video_path: str | Path,
    events: list[MaxStrokeEvent],
    keyframe_dir: str | Path,
) -> dict[int, Path]:
    output_dir = ensure_dir(keyframe_dir)
    paths: dict[int, Path] = {}
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video for keyframes: {video_path}")
    for event in events:
        capture.set(cv2.CAP_PROP_POS_FRAMES, event.frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        path = output_dir / f"event_{event.event_index:04d}.jpg"
        cv2.imwrite(str(path), frame)
        paths[event.event_index] = path.resolve()
    capture.release()
    return paths


def save_keyframes_hlg_sdr(
    video_path: str | Path,
    events: list[MaxStrokeEvent],
    keyframe_dir: str | Path,
    *,
    width: int,
    height: int,
    percentile: float = 99.8,
    exposure: float = 1.0,
) -> dict[int, Path]:
    output_dir = ensure_dir(keyframe_dir)
    paths: dict[int, Path] = {}
    for event in events:
        path = output_dir / f"event_{event.event_index:04d}.png"
        paths[event.event_index] = save_hlg_sdr_frame(
            video_path,
            event.timestamp_sec,
            path,
            width,
            height,
            percentile=percentile,
            exposure=exposure,
        )
    return paths


def save_keyframes_quicklook_srgb(
    video_path: str | Path,
    events: list[MaxStrokeEvent],
    keyframe_dir: str | Path,
    *,
    size: int = 1920,
) -> dict[int, Path]:
    output_dir = ensure_dir(keyframe_dir)
    paths: dict[int, Path] = {}
    for event in events:
        path = output_dir / f"event_{event.event_index:04d}.png"
        paths[event.event_index] = save_quicklook_srgb_png(
            video_path,
            event.timestamp_sec,
            path,
            size=size,
        )
    return paths


def save_event_frame_strips(
    video_path: str | Path,
    events: list[MaxStrokeEvent],
    strip_dir: str | Path,
    fps: float,
    offsets_sec: tuple[float, float, float] = (-0.2, 0.0, 0.2),
    thumb_width: int = 220,
) -> dict[int, Path]:
    output_dir = ensure_dir(strip_dir)
    paths: dict[int, Path] = {}
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video for frame strips: {video_path}")
    max_frame = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    for event in events:
        thumbs: list[np.ndarray] = []
        for offset in offsets_sec:
            frame_index = max(0, min(max_frame, int(round((event.timestamp_sec + offset) * fps))))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                frame = np.zeros((160, thumb_width, 3), dtype=np.uint8)
            height, width = frame.shape[:2]
            thumb_height = max(1, int(round(height * thumb_width / max(1, width))))
            thumb = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (thumb_width, 28), (0, 0, 0), -1)
            label = f"{offset:+.1f}s f{frame_index}"
            cv2.putText(thumb, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if abs(offset) < 1e-6:
                cv2.rectangle(thumb, (1, 1), (thumb_width - 2, thumb_height - 2), (0, 0, 255), 3)
            thumbs.append(thumb)
        strip = np.hstack(thumbs)
        cv2.rectangle(strip, (0, 28), (strip.shape[1], 54), (0, 0, 0), -1)
        review = f" review={event.review_reasons}" if event.review_required else ""
        label = (
            f"#{event.event_index:04d} {event.timestamp_sec:.3f}s "
            f"{event.phase_label} {event.confidence_label} {event.detection_type}{review}"
        )
        cv2.putText(strip, label[:120], (6, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        path = output_dir / f"event_{event.event_index:04d}_strip.jpg"
        cv2.imwrite(str(path), strip)
        paths[event.event_index] = path.resolve()
    capture.release()
    return paths


def save_event_frame_strips_quicklook_srgb(
    video_path: str | Path,
    events: list[MaxStrokeEvent],
    strip_dir: str | Path,
    fps: float,
    *,
    size: int = 1920,
    offsets_sec: tuple[float, float, float] = (-0.2, 0.0, 0.2),
    thumb_width: int = 220,
) -> dict[int, Path]:
    output_dir = ensure_dir(strip_dir)
    paths: dict[int, Path] = {}
    temp_frame_dir = ensure_dir(output_dir / "_frames")
    for event in events:
        thumbs: list[np.ndarray] = []
        for offset in offsets_sec:
            timestamp = max(0.0, event.timestamp_sec + offset)
            frame_index = int(round(timestamp * fps))
            frame_path = temp_frame_dir / f"event_{event.event_index:04d}_{offset:+.1f}.png"
            save_quicklook_srgb_png(video_path, timestamp, frame_path, size=size)
            frame = cv2.imread(str(frame_path))
            frame_path.unlink(missing_ok=True)
            if frame is None:
                frame = np.zeros((160, thumb_width, 3), dtype=np.uint8)
            height, width = frame.shape[:2]
            thumb_height = max(1, int(round(height * thumb_width / max(1, width))))
            thumb = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (thumb_width, 28), (0, 0, 0), -1)
            label = f"{offset:+.1f}s f{frame_index}"
            cv2.putText(thumb, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if abs(offset) < 1e-6:
                cv2.rectangle(thumb, (1, 1), (thumb_width - 2, thumb_height - 2), (0, 0, 255), 3)
            thumbs.append(thumb)
        strip = np.hstack(thumbs)
        cv2.rectangle(strip, (0, 28), (strip.shape[1], 54), (0, 0, 0), -1)
        review = f" review={event.review_reasons}" if event.review_required else ""
        label = (
            f"#{event.event_index:04d} {event.timestamp_sec:.3f}s "
            f"{event.phase_label} {event.confidence_label} {event.detection_type}{review}"
        )
        cv2.putText(strip, label[:120], (6, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        path = output_dir / f"event_{event.event_index:04d}_strip.png"
        cv2.imwrite(str(path), strip)
        paths[event.event_index] = path.resolve()
    try:
        temp_frame_dir.rmdir()
    except OSError:
        pass
    return paths


def save_event_frame_strips_hlg_sdr(
    video_path: str | Path,
    events: list[MaxStrokeEvent],
    strip_dir: str | Path,
    fps: float,
    *,
    width: int,
    height: int,
    percentile: float = 99.8,
    exposure: float = 1.0,
    offsets_sec: tuple[float, float, float] = (-0.2, 0.0, 0.2),
    thumb_width: int = 220,
) -> dict[int, Path]:
    output_dir = ensure_dir(strip_dir)
    paths: dict[int, Path] = {}
    for event in events:
        thumbs: list[np.ndarray] = []
        for offset in offsets_sec:
            timestamp = max(0.0, event.timestamp_sec + offset)
            frame_index = int(round(timestamp * fps))
            rgb = extract_hlg_sdr_frame(
                video_path,
                timestamp,
                width,
                height,
                percentile=percentile,
                exposure=exposure,
            )
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            thumb_height = max(1, int(round(height * thumb_width / max(1, width))))
            thumb = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (thumb_width, 28), (0, 0, 0), -1)
            label = f"{offset:+.1f}s f{frame_index}"
            cv2.putText(thumb, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if abs(offset) < 1e-6:
                cv2.rectangle(thumb, (1, 1), (thumb_width - 2, thumb_height - 2), (0, 0, 255), 3)
            thumbs.append(thumb)
        strip = np.hstack(thumbs)
        cv2.rectangle(strip, (0, 28), (strip.shape[1], 54), (0, 0, 0), -1)
        review = f" review={event.review_reasons}" if event.review_required else ""
        label = (
            f"#{event.event_index:04d} {event.timestamp_sec:.3f}s "
            f"{event.phase_label} {event.confidence_label} {event.detection_type}{review}"
        )
        cv2.putText(strip, label[:120], (6, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        path = output_dir / f"event_{event.event_index:04d}_strip.png"
        cv2.imwrite(str(path), strip)
        paths[event.event_index] = path.resolve()
    return paths


def save_contact_sheet(
    events: list[MaxStrokeEvent],
    keyframe_paths: dict[int, Path],
    output_path: str | Path,
    thumb_width: int = 220,
    columns: int = 8,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = max(1, int(columns))
    thumb_width = max(80, int(thumb_width))
    if not events:
        blank = np.full((160, thumb_width * columns, 3), 245, dtype=np.uint8)
        cv2.putText(blank, "No max-stroke events detected", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
        cv2.imwrite(str(output_path), blank)
        return output_path

    thumbs: list[np.ndarray] = []
    for event in events:
        path = keyframe_paths.get(event.event_index)
        frame = cv2.imread(str(path)) if path is not None else None
        if frame is None:
            frame = np.zeros((160, thumb_width, 3), dtype=np.uint8)
        height, width = frame.shape[:2]
        thumb_height = max(1, int(round(height * thumb_width / max(1, width))))
        thumb = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumb, (0, 0), (thumb_width, 32), (0, 0, 0), -1)
        label = f"#{event.event_index:03d} f{event.frame_index} {event.phase_label} {event.confidence_label}"
        cv2.putText(thumb, label, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            thumb,
            f"{event.timestamp_sec:.2f}s {event.detection_type}",
            (5, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if event.review_required:
            cv2.rectangle(thumb, (1, 1), (thumb_width - 2, thumb_height - 2), (0, 0, 255), 4)
        elif event.confidence_label == "medium":
            cv2.rectangle(thumb, (1, 1), (thumb_width - 2, thumb_height - 2), (0, 215, 255), 3)
        thumbs.append(thumb)

    thumb_height = max(thumb.shape[0] for thumb in thumbs)
    padded: list[np.ndarray] = []
    for thumb in thumbs:
        if thumb.shape[0] < thumb_height:
            pad = np.zeros((thumb_height - thumb.shape[0], thumb.shape[1], 3), dtype=np.uint8)
            thumb = np.vstack([thumb, pad])
        padded.append(thumb)
    rows: list[np.ndarray] = []
    for start in range(0, len(padded), columns):
        row = padded[start : start + columns]
        while len(row) < columns:
            row.append(np.zeros((thumb_height, thumb_width, 3), dtype=np.uint8))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    cv2.imwrite(str(output_path), sheet)
    return output_path


def _write_summary(
    path: str | Path,
    video_path: Path,
    analysis: MaxStrokeAnalysis,
    keyframe_paths: dict[int, Path],
    diagnostics_dir: Path,
    config: dict[str, Any],
) -> None:
    confidence_values = [event.confidence for event in analysis.events]
    filled_count = sum(1 for event in analysis.events if event.filled)
    low_count = sum(1 for event in analysis.events if event.confidence_label == "low")
    review_count = sum(1 for event in analysis.events if event.review_required)
    valid_count = sum(1 for event in analysis.events if event.is_valid_event)
    phase_counts: dict[str, int] = {}
    phase_anomaly_count = 0
    for event in analysis.events:
        phase_counts[event.phase_label] = phase_counts.get(event.phase_label, 0) + 1
        if event.phase_anomaly:
            phase_anomaly_count += 1
    payload = {
        "video_path": str(video_path),
        "event_count": len(analysis.events),
        "candidate_count": len(analysis.candidates),
        "rejected_candidate_count": len(analysis.rejected_candidates),
        "filled_event_count": filled_count,
        "low_confidence_event_count": low_count,
        "review_required_event_count": review_count,
        "valid_event_count": valid_count,
        "phase_anomaly_event_count": phase_anomaly_count,
        "phase_counts": phase_counts,
        "confidence_median": None if not confidence_values else round(float(np.median(confidence_values)), 6),
        "fps": analysis.fps,
        "audio_sr": analysis.audio_sr,
        "video_duration_sec": round(analysis.video_duration_sec, 6),
        "estimated_period_sec": round(analysis.estimated_period_sec, 6),
        "audio_to_frame_offset_sec": float(config["audio_to_frame_offset_sec"]),
        "keyframe_export_mode": str(config.get("keyframe_export_mode", "opencv")),
        "hlg_sdr_percentile": float(config.get("hlg_sdr_percentile", 99.8)),
        "hlg_sdr_exposure": float(config.get("hlg_sdr_exposure", 1.0)),
        "quicklook_render_size": int(config.get("quicklook_render_size", 1920)),
        "keyframe_count": len(keyframe_paths),
        "diagnostics_dir": str(diagnostics_dir),
        "notes": [
            "Max-stroke audio events are treated as half-cycle maximum-stroke phases.",
            "phase_label alternates within each active audio window; full cycles contain two half-cycle events.",
            "phase_anchor_time_sec and phase_anchor_label can calibrate positive/negative naming from an audio-time anchor.",
            "valid_after_sec, periodic run splitting, and run scoring are audio-only filters for startup noise and changeover sounds.",
            "valid_events.csv excludes review_required, gap-anomaly, phase-anomaly, inferred, and isolated events by default.",
            "Video frames are saved only for human review; frame pixels are not used to accept, reject, or annotate events.",
            "Use audio_to_frame_offset_sec only to save the corresponding video frame after audio-only detection.",
            "Inspect contact_sheet.jpg and diagnostics/window_*.png before using frames for crack analysis.",
        ],
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_max_stroke_video(
    video_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
) -> dict[str, object]:
    video_path = Path(video_path).resolve()
    output_dir = ensure_dir(Path(output_dir).resolve())
    config_path = Path(config_path).resolve()
    config = load_max_stroke_config(config_path)

    fps, frame_count, duration, width, height = read_video_metadata(video_path)
    wav_path = output_dir / "audio.wav"
    extract_audio_from_video(video_path, wav_path, int(config["target_sr"]))
    sr, waveform = load_audio(wav_path)
    analysis = detect_max_stroke_events_from_audio(
        waveform=waveform,
        sr=sr,
        fps=fps,
        video_duration_sec=duration,
        config=config,
    )
    _finalize_event_review_fields(analysis.events, config)

    keyframe_mode = str(config.get("keyframe_export_mode", "opencv")).lower()
    use_hlg_sdr = keyframe_mode == "hlg_sdr"
    use_quicklook_srgb = keyframe_mode in {"quicklook_srgb", "quicktime_srgb", "quicklook-srgb"}
    if use_quicklook_srgb:
        keyframe_dir = output_dir / "keyframes_quicktime_srgb"
        strip_dir = output_dir / "frame_strips_quicktime_srgb"
    elif use_hlg_sdr:
        keyframe_dir = output_dir / "keyframes_sdr"
        strip_dir = output_dir / "frame_strips_sdr"
    else:
        keyframe_dir = output_dir / "keyframes"
        strip_dir = output_dir / "frame_strips"
    diagnostics_dir = ensure_dir(output_dir / "diagnostics")
    if use_quicklook_srgb:
        keyframe_paths = save_keyframes_quicklook_srgb(
            video_path,
            analysis.events,
            keyframe_dir,
            size=int(config["quicklook_render_size"]),
        )
    elif use_hlg_sdr:
        keyframe_paths = save_keyframes_hlg_sdr(
            video_path,
            analysis.events,
            keyframe_dir,
            width=width,
            height=height,
            percentile=float(config["hlg_sdr_percentile"]),
            exposure=float(config["hlg_sdr_exposure"]),
        )
    else:
        keyframe_paths = save_keyframes(video_path, analysis.events, keyframe_dir)
    if use_quicklook_srgb:
        frame_strip_paths = save_event_frame_strips_quicklook_srgb(
            video_path,
            analysis.events,
            strip_dir,
            fps=fps,
            size=int(config["quicklook_render_size"]),
        )
    elif use_hlg_sdr:
        frame_strip_paths = save_event_frame_strips_hlg_sdr(
            video_path,
            analysis.events,
            strip_dir,
            fps=fps,
            width=width,
            height=height,
            percentile=float(config["hlg_sdr_percentile"]),
            exposure=float(config["hlg_sdr_exposure"]),
        )
    else:
        frame_strip_paths = save_event_frame_strips(video_path, analysis.events, strip_dir, fps=fps)
    contact_sheet_ext = ".png" if (use_hlg_sdr or use_quicklook_srgb) else ".jpg"
    contact_sheet_path = save_contact_sheet(
        analysis.events,
        keyframe_paths,
        output_dir / f"contact_sheet{contact_sheet_ext}",
        thumb_width=int(config["contact_sheet_thumb_width"]),
        columns=int(config["contact_sheet_columns"]),
    )
    events_csv_path = output_dir / "max_stroke_events.csv"
    valid_events_csv_path = output_dir / "valid_events.csv"
    rejected_csv_path = diagnostics_dir / "rejected_candidates.csv"
    _write_csv(
        events_csv_path,
        MAX_STROKE_EVENT_FIELDS,
        _event_rows(analysis.events, keyframe_paths, frame_strip_paths),
    )
    valid_events = [event for event in analysis.events if event.is_valid_event]
    valid_contact_sheet_path = save_contact_sheet(
        valid_events,
        keyframe_paths,
        output_dir / f"valid_contact_sheet{contact_sheet_ext}",
        thumb_width=int(config["contact_sheet_thumb_width"]),
        columns=int(config["contact_sheet_columns"]),
    )
    _write_csv(
        valid_events_csv_path,
        MAX_STROKE_EVENT_FIELDS,
        _event_rows(valid_events, keyframe_paths, frame_strip_paths),
    )
    _write_csv(rejected_csv_path, REJECTED_CANDIDATE_FIELDS, _candidate_rows(analysis.rejected_candidates))
    plot_max_stroke_audio_score(analysis, diagnostics_dir / "audio_score.png")
    plot_max_stroke_windows(analysis, diagnostics_dir)
    _write_summary(output_dir / "summary.json", video_path, analysis, keyframe_paths, diagnostics_dir, config)
    write_config_snapshot(output_dir / "config_used.yaml", {"max_stroke": config})

    return {
        "video": video_path.name,
        "video_path": str(video_path),
        "event_count": len(analysis.events),
        "candidate_count": len(analysis.candidates),
        "rejected_candidate_count": len(analysis.rejected_candidates),
        "filled_event_count": sum(1 for event in analysis.events if event.filled),
        "low_confidence_event_count": sum(1 for event in analysis.events if event.confidence_label == "low"),
        "review_required_event_count": sum(1 for event in analysis.events if event.review_required),
        "valid_event_count": len(valid_events),
        "phase_anomaly_event_count": sum(1 for event in analysis.events if event.phase_anomaly),
        "positive_phase_count": sum(1 for event in analysis.events if event.phase_label == "positive"),
        "negative_phase_count": sum(1 for event in analysis.events if event.phase_label == "negative"),
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration,
        "estimated_period_sec": analysis.estimated_period_sec,
        "events_csv_path": str(events_csv_path.resolve()),
        "valid_events_csv_path": str(valid_events_csv_path.resolve()),
        "rejected_candidates_csv_path": str(rejected_csv_path.resolve()),
        "contact_sheet_path": str(contact_sheet_path.resolve()),
        "valid_contact_sheet_path": str(valid_contact_sheet_path.resolve()),
        "summary_path": str((output_dir / "summary.json").resolve()),
        "keyframes_dir": str(keyframe_dir.resolve()),
        "frame_strips_dir": str(strip_dir.resolve()),
        "diagnostics_dir": str(diagnostics_dir.resolve()),
    }
