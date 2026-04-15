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
