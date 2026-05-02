from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bend_counter_mpl"))

import matplotlib.pyplot as plt
import numpy as np

from .types import AudioAnalysis, MaxStrokeAnalysis, MaxStrokeEvent


def _plot_peak_markers(
    axis,
    times_s: np.ndarray,
    values: np.ndarray,
    label: str,
    color: str,
) -> None:
    if times_s.size == 0 or values.size == 0:
        return
    axis.scatter(
        times_s,
        values,
        s=24,
        color=color,
        label=label,
        zorder=4,
    )


def plot_audio_envelope(audio: AudioAnalysis, path: str | Path) -> None:
    if audio.envelope.size == 0:
        return
    times = np.arange(audio.envelope.size) / audio.sr
    candidate_times = np.asarray([candidate.peak_time_s for candidate in audio.candidates], dtype=np.float32)
    candidate_values = np.asarray([candidate.peak_value for candidate in audio.candidates], dtype=np.float32)
    valley_times = np.asarray([point.time_s for point in audio.turning_points], dtype=np.float32)
    valley_values = np.asarray([point.value for point in audio.turning_points], dtype=np.float32)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(times, audio.waveform, color="tab:gray", linewidth=0.8, label="Raw waveform")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Raw audio waveform")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(times, audio.filtered, color="tab:blue", linewidth=0.8, label="Filtered waveform")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_title("Band-pass filtered waveform")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)

    axes[2].plot(times, audio.envelope, label="Envelope", linewidth=1.0, color="tab:blue")
    axes[2].plot(times, audio.threshold_hi, label="High threshold", linewidth=0.9, color="tab:orange")
    axes[2].plot(times, audio.threshold_lo, label="Low threshold", linewidth=0.9, color="tab:green")
    _plot_peak_markers(axes[2], candidate_times, candidate_values, label="Main peaks", color="tab:red")
    _plot_peak_markers(axes[2], valley_times, valley_values, label="Valleys", color="tab:purple")
    if audio.turning_envelope is not None and audio.turning_envelope.size:
        turning_env_times = np.arange(audio.turning_envelope.size) / audio.sr
        axes[2].plot(
            turning_env_times,
            audio.turning_envelope,
            label="Turning envelope",
            linewidth=1.0,
            color="tab:purple",
            alpha=0.55,
        )
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_title("Envelope, adaptive thresholds, peaks, valleys, and trend envelope")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.2)
    fig.suptitle("Audio processing overview", fontsize=16)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _nearest_score_values(analysis: MaxStrokeAnalysis, events: list[MaxStrokeEvent]) -> np.ndarray:
    if not events or analysis.score_series.time_s.size == 0:
        return np.zeros(0, dtype=np.float32)
    values = []
    times = analysis.score_series.time_s
    scores = analysis.score_series.score
    for event in events:
        idx = int(np.argmin(np.abs(times - event.candidate_time_sec)))
        values.append(float(scores[idx]))
    return np.asarray(values, dtype=np.float32)


def plot_max_stroke_audio_score(
    analysis: MaxStrokeAnalysis,
    path: str | Path,
) -> None:
    series = analysis.score_series
    if series.score.size == 0:
        return

    accepted_events = analysis.events
    inferred_events = [event for event in accepted_events if event.filled]
    detected_events = [event for event in accepted_events if not event.filled]
    rejected_times = np.asarray([candidate.time_s for candidate in analysis.rejected_candidates], dtype=np.float32)
    rejected_scores = np.asarray([candidate.score for candidate in analysis.rejected_candidates], dtype=np.float32)

    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    axes[0].plot(series.time_s, series.score, color="tab:blue", linewidth=0.8, label="Composite score")
    axes[0].plot(series.time_s, series.threshold, color="tab:orange", linewidth=0.8, label="Dynamic threshold")
    axes[0].plot(series.time_s, series.low_threshold, color="tab:green", linewidth=0.8, label="Low threshold")
    if rejected_times.size:
        axes[0].scatter(rejected_times, rejected_scores, s=14, color="tab:gray", alpha=0.55, label="Filtered candidates")
    if detected_events:
        axes[0].scatter(
            [event.candidate_time_sec for event in detected_events],
            _nearest_score_values(analysis, detected_events),
            s=22,
            color="tab:red",
            label="Final events",
            zorder=4,
        )
    if inferred_events:
        axes[0].scatter(
            [event.candidate_time_sec for event in inferred_events],
            _nearest_score_values(analysis, inferred_events),
            s=34,
            marker="x",
            color="tab:purple",
            label="Inferred events",
            zorder=5,
        )
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.0, max(1.0, float(np.quantile(series.score, 0.995)) * 1.10))
    axes[0].set_title("Audio composite score, thresholds, candidates, and final max-stroke events")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(series.time_s, series.envelope_z, linewidth=0.8, label="Envelope z")
    axes[1].plot(series.time_s, series.rms_z, linewidth=0.8, label="RMS z")
    axes[1].plot(series.time_s, series.flux_z, linewidth=0.8, label="Spectral flux z")
    axes[1].set_ylabel("Robust z")
    axes[1].set_title("Main score components")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)

    axes[2].plot(series.time_s, series.high_band_z, linewidth=0.8, label="High-band z")
    axes[2].plot(series.time_s, series.target_ratio_z, linewidth=0.8, label="Target-band ratio z")
    for event in accepted_events:
        color = "tab:purple" if event.filled else "tab:red"
        axes[2].axvline(event.candidate_time_sec, color=color, linewidth=0.5, alpha=0.35)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Robust z")
    axes[2].set_title("Secondary components and event timing")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.2)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_max_stroke_windows(
    analysis: MaxStrokeAnalysis,
    output_dir: str | Path,
) -> list[Path]:
    series = analysis.score_series
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if series.score.size == 0 or not analysis.events:
        return []

    paths: list[Path] = []
    window_ids = sorted({event.active_window_id for event in analysis.events})
    for active_window_id in window_ids:
        events = [event for event in analysis.events if event.active_window_id == active_window_id]
        rejected = [
            candidate
            for candidate in analysis.rejected_candidates
            if candidate.active_window_id == active_window_id
        ]
        if not events:
            continue
        start_s = max(0.0, min(event.candidate_time_sec for event in events) - 1.0)
        end_s = max(event.candidate_time_sec for event in events) + 1.0
        mask = (series.time_s >= start_s) & (series.time_s <= end_s)
        if not np.any(mask):
            continue

        fig, axis = plt.subplots(1, 1, figsize=(14, 4))
        axis.plot(series.time_s[mask], series.score[mask], color="tab:blue", linewidth=1.0, label="Composite score")
        axis.plot(series.time_s[mask], series.threshold[mask], color="tab:orange", linewidth=0.9, label="Dynamic threshold")
        axis.plot(series.time_s[mask], series.low_threshold[mask], color="tab:green", linewidth=0.9, label="Low threshold")
        if rejected:
            axis.scatter(
                [candidate.time_s for candidate in rejected],
                [candidate.score for candidate in rejected],
                s=20,
                color="tab:gray",
                label="Filtered candidates",
                zorder=3,
            )
        for event in events:
            color = "tab:purple" if event.filled else "tab:red"
            marker = "x" if event.filled else "o"
            score_value = float(series.score[int(np.argmin(np.abs(series.time_s - event.candidate_time_sec)))])
            axis.scatter([event.candidate_time_sec], [score_value], s=42, color=color, marker=marker, zorder=5)
            axis.axvline(event.candidate_time_sec, color=color, linewidth=0.8, alpha=0.45)
            axis.text(
                event.candidate_time_sec,
                score_value,
                f" {event.event_index}",
                fontsize=8,
                va="bottom",
                color=color,
            )
        axis.set_title(f"Active window {active_window_id}: final events, inferred events, and filtered candidates")
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Score")
        local_scores = series.score[mask]
        axis.set_ylim(0.0, max(1.0, float(np.quantile(local_scores, 0.995)) * 1.10))
        axis.legend(loc="upper right")
        axis.grid(alpha=0.2)
        fig.tight_layout()
        path = output_dir / f"window_{active_window_id:03d}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
