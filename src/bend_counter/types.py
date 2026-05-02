from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass(slots=True)
class AudioCandidate:
    start_sample: int
    end_sample: int
    peak_sample: int
    start_time_s: float
    end_time_s: float
    peak_time_s: float
    peak_value: float


@dataclass(slots=True)
class AudioTurningPoint:
    sample: int
    time_s: float
    value: float
    source: str
    score: float = 0.0
    left_peak_time_s: float | None = None
    right_peak_time_s: float | None = None
    matched_peak_time_s: float | None = None
    peak_interval_index: int | None = None


@dataclass(slots=True)
class AudioAnalysis:
    sr: int
    waveform: np.ndarray
    filtered: np.ndarray
    envelope: np.ndarray
    threshold_hi: np.ndarray
    threshold_lo: np.ndarray
    segments: list[tuple[int, int]]
    candidates: list[AudioCandidate]
    turning_envelope: np.ndarray | None = None
    turning_point_candidates: list[AudioTurningPoint] = field(default_factory=list)
    turning_points: list[AudioTurningPoint] = field(default_factory=list)
    wav_path: Path | None = None


@dataclass(slots=True)
class FusionEvent:
    event_id: int
    audio_time_s: float | None
    video_time_s: float | None
    frame_idx: int | None
    counted: bool
    confidence: str
    reason: str
    frame_path: str = ""
    score: float = 0.0
    video_match_score: float = 0.0
    audio_peaks_in_cycle: int = 0
    cycle_start_s: float | None = None
    cycle_end_s: float | None = None


@dataclass(slots=True)
class FusionResult:
    events: list[FusionEvent]
    final_count: int
    unmatched_audio_events: int
    lag_s: float
    match_window_s: float
    used_audio_candidates: int = 0


@dataclass(slots=True)
class RunArtifacts:
    output_dir: Path
    summary_path: Path
    events_csv_path: Path
    main_peaks_csv_path: Path
    audio_plot_path: Path
    config_snapshot_path: Path
    wav_path: Path


@dataclass(slots=True)
class AnalysisSummary:
    video_path: str
    final_count: int
    audio_candidate_count: int
    unmatched_audio_events: int
    fps: float
    used_audio_candidates: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AudioScoreSeries:
    time_s: np.ndarray
    score: np.ndarray
    threshold: np.ndarray
    low_threshold: np.ndarray
    envelope_z: np.ndarray
    rms_z: np.ndarray
    flux_z: np.ndarray
    high_band_z: np.ndarray
    target_ratio_z: np.ndarray


@dataclass(slots=True)
class MaxStrokeEvent:
    event_index: int
    timestamp_sec: float
    frame_index: int
    confidence: float
    detection_type: str
    score: float
    estimated_period_sec: float
    audio_to_frame_offset_sec: float
    active_window_id: int
    candidate_time_sec: float
    threshold: float
    prominence: float
    filled: bool
    cycle_index: int = 0
    half_cycle_index: int = 0
    phase_index: int = 0
    phase_label: str = ""
    rejected_reason: str = ""
    confidence_label: str = ""
    score_margin: float = 0.0
    gap_prev_sec: float | None = None
    period_error_sec: float | None = None
    gap_multiple: float | None = None
    expected_missing_periods: int = 0
    gap_anomaly: str = ""
    phase_anomaly: str = ""
    review_required: bool = False
    review_reasons: str = ""
    visual_quality_score: float = 1.0
    visual_obstruction_score: float = 0.0
    is_valid_event: bool = False
    validity_reason: str = ""


@dataclass(slots=True)
class MaxStrokeCandidate:
    candidate_id: int
    time_s: float
    score: float
    threshold: float
    low_threshold: float
    prominence: float
    width_s: float
    accepted: bool = False
    rejected_reason: str = ""
    active_window_id: int = 0
    detection_type: str = "candidate"


@dataclass(slots=True)
class MaxStrokeAnalysis:
    events: list[MaxStrokeEvent]
    candidates: list[MaxStrokeCandidate]
    rejected_candidates: list[MaxStrokeCandidate]
    score_series: AudioScoreSeries
    fps: float
    audio_sr: int
    video_duration_sec: float
    estimated_period_sec: float
