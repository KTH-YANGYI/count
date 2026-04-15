from __future__ import annotations

import unittest

from bend_counter.reporting import build_main_peaks_rows
from bend_counter.types import AudioCandidate


class ReportingTests(unittest.TestCase):
    def test_build_main_peaks_rows_serializes_peak_fields(self) -> None:
        rows = build_main_peaks_rows(
            [
                AudioCandidate(
                    start_sample=100,
                    end_sample=140,
                    peak_sample=120,
                    start_time_s=0.625,
                    end_time_s=0.875,
                    peak_time_s=0.75,
                    peak_value=0.42,
                )
            ]
        )

        self.assertEqual(2, len(rows))
        self.assertEqual("main_peak", rows[0]["marker_type"])
        self.assertEqual(1, rows[0]["peak_id"])
        self.assertEqual(0.75, rows[0]["peak_time_s"])
        self.assertEqual(0.42, rows[0]["peak_value"])
        self.assertEqual(120, rows[0]["peak_sample"])
        self.assertEqual(0.625, rows[0]["segment_start_s"])
        self.assertEqual(0.875, rows[0]["segment_end_s"])
        self.assertEqual("last_peak_plus_2s", rows[1]["marker_type"])
        self.assertEqual(2, rows[1]["peak_id"])
        self.assertEqual(2.75, rows[1]["peak_time_s"])
        self.assertEqual("", rows[1]["peak_value"])


if __name__ == "__main__":
    unittest.main()
