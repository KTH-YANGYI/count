from __future__ import annotations

import unittest

import numpy as np

from bend_counter.audio_processing import (
    build_turning_trend_envelope,
    detect_audio_turning_points,
    detect_turning_valleys_from_envelope,
    detect_audio_segments,
    filter_main_peaks_by_relative_height,
    filter_turning_points_by_max_gap,
    filter_turning_points_near_video_start,
    filter_turning_points_near_video_end,
    filter_turning_points_by_consistent_level,
    merge_segments,
    pick_audio_main_peaks,
    select_turning_points_by_previous_alignment,
)
from bend_counter.types import AudioCandidate, AudioTurningPoint


class AudioProcessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "bandpass_low_hz": 300,
            "bandpass_high_hz": 3000,
            "envelope_smooth_ms": 20,
            "baseline_window_s": 0.2,
            "high_k": 3.0,
            "low_k": 1.5,
            "merge_gap_ms": 80,
            "min_event_ms": 10,
            "max_event_ms": 400,
            "min_cycle_gap_ms": 350,
        }

    def test_ringing_envelope_collapses_to_one_candidate(self) -> None:
        sr = 1000
        env = np.zeros(1000, dtype=np.float32)
        env[400:520] = np.array(
            [0.2, 0.5, 1.0, 0.7, 0.4, 0.8, 1.1, 0.6, 0.3, 0.9] * 12,
            dtype=np.float32,
        )
        threshold_hi = np.full_like(env, 0.75)
        threshold_lo = np.full_like(env, 0.25)

        segments = detect_audio_segments(
            env,
            threshold_hi,
            threshold_lo,
            min_event_samples=5,
            max_event_samples=None,
        )
        merged = merge_segments(segments, merge_gap_samples=20)
        candidates = pick_audio_main_peaks(
            env,
            merged,
            sr=sr,
            min_cycle_gap_samples=200,
            prominence_quantile=0.0,
            prominence_ratio=0.0,
            prominence_threshold_scale=1.0,
        )

        self.assertEqual(1, len(candidates))
        self.assertGreater(candidates[0].peak_time_s, 0.39)
        self.assertLess(candidates[0].peak_time_s, 0.53)

    def test_close_segments_are_merged(self) -> None:
        merged = merge_segments([(10, 20), (24, 30), (50, 55)], merge_gap_samples=5)
        self.assertEqual([(10, 30), (50, 55)], merged)

    def test_main_peak_lockout_keeps_strongest_peak_within_window(self) -> None:
        sr = 1000
        env = np.zeros(5000, dtype=np.float32)
        env[1000] = 0.7
        env[1600] = 1.0
        env[3200] = 0.8
        threshold_hi = np.full_like(env, 0.1)
        segments = [(995, 1005), (1595, 1605), (3195, 3205)]

        candidates = pick_audio_main_peaks(
            env,
            segments,
            sr=sr,
            min_cycle_gap_samples=1,
            prominence_quantile=0.0,
            prominence_ratio=0.0,
            lockout_samples=2000,
        )

        self.assertEqual(2, len(candidates))
        self.assertEqual(1.6, candidates[0].peak_time_s)
        self.assertEqual(3.2, candidates[1].peak_time_s)

    def test_main_peak_can_be_selected_without_threshold_segment(self) -> None:
        sr = 1000
        env = np.zeros(2000, dtype=np.float32)
        env[800] = 0.52
        threshold_hi = np.full_like(env, 0.6)
        segments: list[tuple[int, int]] = []

        candidates = pick_audio_main_peaks(
            env,
            segments,
            sr=sr,
            min_cycle_gap_samples=1,
            prominence_quantile=0.0,
            prominence_ratio=0.0,
            prominence_threshold_scale=1.0,
        )

        self.assertEqual(1, len(candidates))
        self.assertAlmostEqual(0.8, candidates[0].peak_time_s, places=3)

    def test_main_peak_relative_height_filter_removes_low_outlier(self) -> None:
        candidates = [
            AudioCandidate(0, 0, 1000, 1.0, 1.0, 1.0, 0.92),
            AudioCandidate(0, 0, 2000, 2.0, 2.0, 2.0, 0.88),
            AudioCandidate(0, 0, 3000, 3.0, 3.0, 3.0, 0.40),
        ]

        filtered = filter_main_peaks_by_relative_height(
            candidates,
            min_relative_height=0.5,
        )

        self.assertEqual(2, len(filtered))
        self.assertEqual([1.0, 2.0], [candidate.peak_time_s for candidate in filtered])

    def test_turning_point_level_filter_removes_valley_outlier(self) -> None:
        turning_points = [
            AudioTurningPoint(sample=100, time_s=0.1, value=0.080, source="silent_valley"),
            AudioTurningPoint(sample=200, time_s=0.2, value=0.078, source="silent_valley"),
            AudioTurningPoint(sample=300, time_s=0.3, value=0.126, source="silent_valley"),
            AudioTurningPoint(sample=400, time_s=0.4, value=0.082, source="silent_valley"),
        ]

        filtered = filter_turning_points_by_consistent_level(
            turning_points,
            max_relative_deviation=0.5,
            min_points=3,
        )

        self.assertEqual(3, len(filtered))
        self.assertEqual([0.1, 0.2, 0.4], [point.time_s for point in filtered])

    def test_turning_valleys_find_quiet_middle_between_activity_lobes(self) -> None:
        sr = 1000
        envelope = np.full(6000, 0.04, dtype=np.float32)
        for center in (900, 1500, 2900, 3500):
            start = center - 180
            end = center + 180
            envelope[start:end] += np.hanning(end - start).astype(np.float32) * 0.08
        envelope[1100] = 0.02
        envelope[3200] = 0.02

        turning_points = detect_turning_valleys_from_envelope(
            envelope=envelope,
            sr=sr,
            min_gap_samples=1200,
            context_samples=600,
            min_drop=0.01,
            min_drop_ratio=0.08,
        )

        detected_times = [point.time_s for point in turning_points]
        self.assertTrue(any(abs(time_s - 1.1) <= 0.08 for time_s in detected_times))
        self.assertTrue(any(abs(time_s - 3.2) <= 0.08 for time_s in detected_times))

    def test_turning_valleys_require_min_reference_level_for_ratio_only_match(self) -> None:
        sr = 1000
        envelope = np.full(4000, 0.0022, dtype=np.float32)
        envelope[1200] = 0.0020
        envelope[1900] = 0.0200

        turning_points = detect_turning_valleys_from_envelope(
            envelope=envelope,
            sr=sr,
            min_gap_samples=1000,
            context_samples=800,
            min_drop=0.01,
            min_drop_ratio=0.08,
            min_reference_peak_for_ratio=0.03,
        )

        self.assertEqual([], turning_points)

    def test_turning_point_sequence_prefers_candidate_closer_to_previous_plus_two_seconds(self) -> None:
        candidates = [
            AudioTurningPoint(sample=1000, time_s=1.0, value=0.05, source="silent_valley", score=0.20),
            AudioTurningPoint(sample=2911, time_s=2.911, value=0.05, source="silent_valley", score=0.15),
            AudioTurningPoint(sample=4083, time_s=4.083, value=0.04, source="silent_valley", score=0.25),
        ]

        selected = select_turning_points_by_previous_alignment(
            candidates,
            target_gap_s=2.0,
            min_gap_s=0.40,
            max_gap_s=3.00,
        )

        self.assertEqual([1.0, 2.911], [point.time_s for point in selected[:2]])

    def test_turning_point_sequence_respects_hard_min_gap(self) -> None:
        candidates = [
            AudioTurningPoint(sample=1000, time_s=1.0, value=0.05, source="silent_valley", score=0.20),
            AudioTurningPoint(sample=2500, time_s=2.5, value=0.05, source="silent_valley", score=0.40),
            AudioTurningPoint(sample=2911, time_s=2.911, value=0.05, source="silent_valley", score=0.15),
        ]

        selected = select_turning_points_by_previous_alignment(
            candidates,
            target_gap_s=2.0,
            min_gap_s=1.7,
            max_gap_s=2.50,
        )

        self.assertEqual([1.0, 2.911], [point.time_s for point in selected])

    def test_turning_point_sequence_allows_interval_relaxation_within_same_peak_span(self) -> None:
        candidates = [
            AudioTurningPoint(sample=2500, time_s=2.5, value=0.05, source="silent_valley", score=0.40, peak_interval_index=0),
            AudioTurningPoint(sample=3716, time_s=3.716, value=0.05, source="silent_valley", score=0.20, peak_interval_index=0),
        ]

        selected = select_turning_points_by_previous_alignment(
            candidates,
            target_gap_s=2.0,
            min_gap_s=1.7,
            max_gap_s=2.50,
            interval_min_gap_s=1.2,
        )

        self.assertEqual([2.5, 3.716], [point.time_s for point in selected])

    def test_turning_point_max_gap_filter_discards_far_points(self) -> None:
        turning_points = [
            AudioTurningPoint(sample=1000, time_s=1.0, value=0.05, source="silent_valley"),
            AudioTurningPoint(sample=2900, time_s=2.9, value=0.05, source="silent_valley"),
            AudioTurningPoint(sample=6000, time_s=6.0, value=0.05, source="silent_valley"),
        ]

        filtered = filter_turning_points_by_max_gap(turning_points, max_gap_s=2.5)

        self.assertEqual([1.0, 2.9], [point.time_s for point in filtered])

    def test_turning_point_max_gap_filter_allows_restart_after_long_gap(self) -> None:
        turning_points = [
            AudioTurningPoint(sample=1000, time_s=1.0, value=0.05, source="silent_valley"),
            AudioTurningPoint(sample=2900, time_s=2.9, value=0.05, source="silent_valley"),
            AudioTurningPoint(sample=14000, time_s=14.0, value=0.05, source="silent_valley"),
        ]

        filtered = filter_turning_points_by_max_gap(
            turning_points,
            max_gap_s=2.5,
            reset_gap_s=10.0,
        )

        self.assertEqual([1.0, 2.9, 14.0], [point.time_s for point in filtered])

    def test_turning_point_end_margin_filter_discards_last_second(self) -> None:
        turning_points = [
            AudioTurningPoint(sample=1000, time_s=1.0, value=0.05, source="silent_valley"),
            AudioTurningPoint(sample=9300, time_s=9.3, value=0.05, source="silent_valley"),
        ]

        filtered = filter_turning_points_near_video_end(
            turning_points,
            video_duration_s=10.0,
            end_margin_s=1.0,
        )

        self.assertEqual([1.0], [point.time_s for point in filtered])

    def test_turning_point_start_margin_filter_discards_first_second(self) -> None:
        turning_points = [
            AudioTurningPoint(sample=500, time_s=0.5, value=0.05, source="silent_valley"),
            AudioTurningPoint(sample=1200, time_s=1.2, value=0.05, source="silent_valley"),
        ]

        filtered = filter_turning_points_near_video_start(
            turning_points,
            start_margin_s=1.0,
        )

        self.assertEqual([1.2], [point.time_s for point in filtered])

    def test_turning_trend_envelope_suppresses_narrow_spikes(self) -> None:
        sr = 1000
        rms_envelope = np.full(3000, 0.18, dtype=np.float32)
        rms_envelope[1200:1800] += np.linspace(0.0, 0.04, 600, dtype=np.float32)
        rms_envelope[900] = 0.45
        rms_envelope[2100] = 0.42

        turning_envelope = build_turning_trend_envelope(
            source_envelope=rms_envelope,
            sr=sr,
            trend_window_ms=300.0,
            smooth_ms=500.0,
            pre_smooth_ms=80.0,
        )

        self.assertLess(turning_envelope[900], 0.24)
        self.assertLess(turning_envelope[2100], 0.24)
        self.assertLess(abs(float(turning_envelope[900] - turning_envelope[880])), 0.01)

    def test_detect_audio_turning_points_returns_valley_candidates_only(self) -> None:
        sr = 1000
        waveform = np.zeros(8000, dtype=np.float32)
        source_envelope = np.full(8000, 0.16, dtype=np.float32)
        for center in (1100, 3200, 5400):
            source_envelope[center - 180 : center + 180] -= (
                np.hanning(360).astype(np.float32) * 0.05
            )
        source_envelope = np.clip(source_envelope, 0.02, None)
        main_peaks = [
            AudioCandidate(0, 0, 900, 0.9, 0.9, 0.9, 0.2),
            AudioCandidate(0, 0, 2900, 2.9, 2.9, 2.9, 0.2),
        ]
        config = {
            "turning_rms_window_ms": 50.0,
            "turning_trend_window_ms": 180.0,
            "turning_pre_smooth_ms": 60.0,
            "turning_smooth_ms": 220.0,
            "turning_min_gap_ms": 900.0,
            "turning_context_ms": 600.0,
            "turning_min_drop": 0.01,
            "turning_min_drop_ratio": 0.05,
        }

        turning_envelope, candidate_valleys, valleys = detect_audio_turning_points(
            waveform=waveform,
            sr=sr,
            main_peaks=main_peaks,
            config=config,
            source_envelope=source_envelope,
        )

        self.assertGreater(turning_envelope.size, 0)
        self.assertGreaterEqual(len(candidate_valleys), len(valleys))
        self.assertGreaterEqual(len(valleys), 1)
        self.assertTrue(all(point.source == "silent_valley" for point in valleys))


if __name__ == "__main__":
    unittest.main()
