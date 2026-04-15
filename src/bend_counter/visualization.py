from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .types import AudioAnalysis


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
