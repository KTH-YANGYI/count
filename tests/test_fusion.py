from __future__ import annotations

import unittest

from bend_counter.fusion import run_audio_turning_point_counting
from bend_counter.types import AudioCandidate, AudioTurningPoint


class FusionTests(unittest.TestCase):
    def test_audio_turning_point_counting_emits_one_event_per_turning_point(self) -> None:
        turning_points = [
            AudioTurningPoint(sample=1000, time_s=1.0, value=0.1, source="impact_peak", score=0.2),
            AudioTurningPoint(sample=3000, time_s=3.0, value=0.08, source="silent_valley", score=0.05),
            AudioTurningPoint(sample=5000, time_s=5.0, value=0.1, source="impact_aligned_valley", score=0.2),
        ]
        audio_candidates = [
            AudioCandidate(0, 0, 0, 1.0, 1.0, 1.0, 0.8),
            AudioCandidate(0, 0, 0, 5.0, 5.0, 5.0, 0.75),
        ]

        result = run_audio_turning_point_counting(
            turning_points=turning_points,
            audio_candidates=audio_candidates,
            match_window_s=0.3,
        )

        self.assertEqual(3, result.final_count)
        self.assertEqual(2, result.used_audio_candidates)
        self.assertEqual(0, result.unmatched_audio_events)
        self.assertEqual(
            ["impact_peak", "silent_valley", "impact_aligned_valley"],
            [event.reason for event in result.events],
        )

    def test_audio_turning_point_counting_returns_empty_result_when_no_turning_points(self) -> None:
        result = run_audio_turning_point_counting(
            turning_points=[],
            audio_candidates=[AudioCandidate(0, 0, 0, 1.0, 1.0, 1.0, 0.8)],
            match_window_s=0.3,
        )

        self.assertEqual([], result.events)
        self.assertEqual(0, result.final_count)
        self.assertEqual(1, result.unmatched_audio_events)
        self.assertEqual(0, result.used_audio_candidates)


if __name__ == "__main__":
    unittest.main()
