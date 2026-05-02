from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bend_counter.max_stroke import (
    MAX_STROKE_EVENT_FIELDS,
    _PeakRow,
    _finalize_event_review_fields,
    _make_event,
    detect_max_stroke_events_from_audio,
    iter_video_files,
    save_contact_sheet,
)


def _synthetic_waveform(sr: int, duration_s: float, events_s: list[float], scale: float = 1.0) -> np.ndarray:
    samples = int(sr * duration_s)
    waveform = np.zeros(samples, dtype=np.float32)
    burst_len = int(sr * 0.16)
    t = np.arange(burst_len, dtype=np.float32) / sr
    burst = np.sin(2.0 * np.pi * 420.0 * t) * np.exp(-18.0 * t)
    ring = 0.55 * np.sin(2.0 * np.pi * 650.0 * t) * np.exp(-28.0 * t)
    for event_s in events_s:
        start = int(round(event_s * sr))
        end = min(samples, start + burst_len)
        if end > start:
            waveform[start:end] += scale * (burst[: end - start] + ring[: end - start])
        # A close ringing echo should not become a second event.
        echo_start = start + int(round(0.10 * sr))
        echo_end = min(samples, echo_start + burst_len // 2)
        if echo_end > echo_start:
            waveform[echo_start:echo_end] += 0.35 * scale * burst[: echo_end - echo_start]
    peak = float(np.max(np.abs(waveform)))
    if peak > 0.0:
        waveform /= peak
    return waveform


class MaxStrokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "bandpass_low_hz": 120.0,
            "bandpass_high_hz": 850.0,
            "high_band_low_hz": 550.0,
            "high_band_high_hz": 950.0,
            "frame_ms": 40.0,
            "hop_ms": 20.0,
            "threshold_window_sec": 2.0,
            "threshold_k": 2.0,
            "low_threshold_k": 0.8,
            "global_threshold_quantile": 0.75,
            "low_global_threshold_quantile": 0.55,
            "score_smooth_ms": 40.0,
            "min_peak_distance_sec": 1.2,
            "prominence": 0.5,
            "low_prominence": 0.15,
            "idle_gap_sec": 5.0,
            "run_split_gap_sec": 0.0,
            "min_events_per_active_window": 2,
            "min_periodic_run_events": 3,
            "min_periodic_gap_fraction": 0.60,
            "reject_isolated_runs": True,
            "period_min_sec": 1.5,
            "period_max_sec": 2.5,
            "default_period_sec": 2.0,
            "period_tolerance": 0.35,
            "fill_search_sec": 0.35,
            "max_missing_periods_to_fill": 2,
            "audio_to_frame_offset_sec": 0.0,
            "start_margin_sec": 0.2,
            "end_margin_sec": 0.2,
            "valid_after_sec": 0.0,
            "valid_include_segment_restart": True,
            "phase_start_index": 0,
        }

    def test_repeated_ringing_collapses_to_one_event_per_cycle(self) -> None:
        sr = 2000
        waveform = _synthetic_waveform(sr, 9.0, [1.0, 3.0, 5.0, 7.0])

        analysis = detect_max_stroke_events_from_audio(
            waveform=waveform,
            sr=sr,
            fps=30.0,
            video_duration_sec=9.0,
            config=self.config,
        )

        self.assertEqual(4, len(analysis.events))
        gaps = np.diff([event.candidate_time_sec for event in analysis.events])
        self.assertTrue(np.all(gaps > 1.5))

    def test_two_phase_labels_alternate_per_half_cycle(self) -> None:
        sr = 2000
        waveform = _synthetic_waveform(sr, 9.0, [1.0, 3.0, 5.0, 7.0])

        analysis = detect_max_stroke_events_from_audio(
            waveform=waveform,
            sr=sr,
            fps=30.0,
            video_duration_sec=9.0,
            config=self.config,
        )

        self.assertEqual(["positive", "negative", "positive", "negative"], [event.phase_label for event in analysis.events])
        self.assertEqual([1, 1, 2, 2], [event.cycle_index for event in analysis.events])
        self.assertEqual([0, 1, 2, 3], [event.half_cycle_index for event in analysis.events])

    def test_missing_half_cycle_preserves_phase_parity_and_marks_review(self) -> None:
        sr = 2000
        waveform = _synthetic_waveform(sr, 9.0, [1.0, 3.0, 7.0])
        config = dict(self.config)
        config["run_split_gap_sec"] = -1.0
        config["min_periodic_gap_fraction"] = 0.0

        analysis = detect_max_stroke_events_from_audio(
            waveform=waveform,
            sr=sr,
            fps=30.0,
            video_duration_sec=9.0,
            config=config,
        )

        self.assertEqual(3, len(analysis.events))
        self.assertEqual(["positive", "negative", "negative"], [event.phase_label for event in analysis.events])
        self.assertEqual("missing_half_cycle_phase_gap", analysis.events[-1].phase_anomaly)
        self.assertTrue(analysis.events[-1].review_required)

    def test_valid_after_filters_startup_noise_and_anchor_sets_phase(self) -> None:
        sr = 2000
        waveform = _synthetic_waveform(sr, 18.0, [2.0, 4.0, 9.4, 11.4, 13.4, 15.4])
        config = dict(self.config)
        config["valid_after_sec"] = 8.0
        config["phase_anchor_time_sec"] = 10.0
        config["phase_anchor_label"] = "negative"
        config["phase_anchor_max_distance_sec"] = 1.0

        analysis = detect_max_stroke_events_from_audio(
            waveform=waveform,
            sr=sr,
            fps=30.0,
            video_duration_sec=18.0,
            config=config,
        )

        self.assertEqual(4, len(analysis.events))
        self.assertGreater(analysis.events[0].candidate_time_sec, 8.0)
        self.assertEqual(["negative", "positive", "negative", "positive"], [event.phase_label for event in analysis.events])

    def test_long_changeover_tail_is_rejected_as_review_only_candidates(self) -> None:
        sr = 2000
        waveform = _synthetic_waveform(sr, 17.0, [1.0, 3.0, 5.0, 9.3, 13.5])

        analysis = detect_max_stroke_events_from_audio(
            waveform=waveform,
            sr=sr,
            fps=30.0,
            video_duration_sec=17.0,
            config=self.config,
        )

        self.assertEqual(3, len(analysis.events))
        self.assertTrue(all(event.candidate_time_sec < 7.0 for event in analysis.events))
        self.assertGreaterEqual(len(analysis.rejected_candidates), 2)
        self.assertTrue(
            {"isolated_active_window", "short_periodic_run"}.intersection(
                {candidate.rejected_reason for candidate in analysis.rejected_candidates}
            )
        )

    def test_pattern_restart_first_event_can_still_be_valid(self) -> None:
        sr = 2000
        waveform = _synthetic_waveform(sr, 22.0, [1.0, 3.0, 5.0, 12.0, 14.0, 16.0])

        analysis = detect_max_stroke_events_from_audio(
            waveform=waveform,
            sr=sr,
            fps=30.0,
            video_duration_sec=22.0,
            config=self.config,
        )
        _finalize_event_review_fields(analysis.events, self.config)

        restart_events = [
            event
            for event in analysis.events
            if event.gap_anomaly == "segment_restart"
        ]
        self.assertTrue(restart_events)
        self.assertTrue(restart_events[0].is_valid_event)
        self.assertEqual("valid", restart_events[0].validity_reason)

    def test_audio_offset_changes_frame_index(self) -> None:
        peak = _PeakRow(
            frame_index=0,
            time_s=2.0,
            score=10.0,
            threshold=5.0,
            low_threshold=2.0,
            prominence=3.0,
            width_s=0.1,
        )
        config = dict(self.config)
        config["audio_to_frame_offset_sec"] = 0.20

        event = _make_event(
            peak,
            event_index=1,
            fps=30.0,
            video_duration_sec=10.0,
            period=2.0,
            active_window_id=1,
            gap_prev=None,
            filled=False,
            detection_type="detected",
            config=config,
        )

        self.assertEqual(66, event.frame_index)
        self.assertAlmostEqual(2.20, event.timestamp_sec, places=6)

    def test_contact_sheet_handles_empty_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "contact_sheet.jpg"
            save_contact_sheet([], {}, out)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)

    def test_video_iterator_filters_resource_forks_and_sorts_naturally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["IMG_10.MOV", "._IMG_1.MOV", "IMG_2.mov", "notes.txt", "1.mp4"]:
                (root / name).write_text("", encoding="utf-8")

            videos = [path.name for path in iter_video_files(root)]

        self.assertEqual(["1.mp4", "IMG_2.mov", "IMG_10.MOV"], videos)

    def test_required_csv_fields_are_present(self) -> None:
        for field in [
            "event_index",
            "timestamp_sec",
            "frame_index",
            "confidence",
            "detection_type",
            "cycle_index",
            "half_cycle_index",
            "phase_index",
            "phase_label",
            "score",
            "estimated_period_sec",
            "audio_to_frame_offset_sec",
            "phase_anomaly",
        ]:
            self.assertIn(field, MAX_STROKE_EVENT_FIELDS)


if __name__ == "__main__":
    unittest.main()
