from __future__ import annotations

import unittest

from bend_counter.batch import _build_artifact_summary_row, _serialize_peak_times


class BatchTests(unittest.TestCase):
    def test_serialize_peak_times_uses_semicolon_separated_fixed_precision(self) -> None:
        payload = _serialize_peak_times([1.2, 3.456789, 7.0])
        self.assertEqual("1.200000;3.456789;7.000000", payload)

    def test_build_artifact_summary_row_keeps_paths_and_time_series(self) -> None:
        row = _build_artifact_summary_row(
            "12.mp4",
            {
                "final_count": 2,
                "audio_candidates": 6,
                "used_audio_candidates": 5,
                "wav_path": "outputs/run/12/audio.wav",
                "audio_plot_path": "outputs/run/12/audio_envelope.png",
                "summary_path": "outputs/run/12/summary.json",
                "events_csv_path": "outputs/run/12/events.csv",
                "main_peaks_csv_path": "outputs/run/12/main_peaks.csv",
                "config_snapshot_path": "outputs/run/12/config_used.yaml",
                "main_peak_times_s": [1.0, 3.0],
                "turning_point_candidate_times_s": [1.5, 2.0, 4.0],
                "turning_point_times_s": [2.0, 4.0],
                "main_peaks": [{"peak_id": 1}],
                "turning_point_candidates": [{"turning_point_id": 1}, {"turning_point_id": 2}],
                "turning_points": [{"turning_point_id": 1}],
                "events": [{"event_id": 1}],
            },
        )

        self.assertEqual("12.mp4", row["video"])
        self.assertEqual([1.0, 3.0], row["main_peak_times_s"])
        self.assertEqual([1.5, 2.0, 4.0], row["turning_point_candidate_times_s"])
        self.assertEqual([2.0, 4.0], row["turning_point_times_s"])
        self.assertEqual("outputs/run/12/audio.wav", row["wav_path"])
        self.assertEqual([{"turning_point_id": 1}, {"turning_point_id": 2}], row["turning_point_candidates"])
        self.assertEqual([{"turning_point_id": 1}], row["turning_points"])


if __name__ == "__main__":
    unittest.main()
