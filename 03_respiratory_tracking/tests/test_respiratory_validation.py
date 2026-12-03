import unittest

import numpy as np

from src.respiration import estimate_respiratory_rate
from src.signal_processing import preprocess_signal


class RespiratoryValidationTests(unittest.TestCase):
    def test_timestamp_jitter_at_10_and_15_fps(self) -> None:
        for fps in (10, 15):
            for expected_bpm in (12.0, 24.0, 36.0):
                with self.subTest(fps=fps, expected_bpm=expected_bpm):
                    rng = np.random.default_rng(fps * 100 + int(expected_bpm))
                    nominal_times = np.arange(fps * 100, dtype=np.float64) / fps
                    jitter = rng.normal(0.0, 0.008, size=nominal_times.size)
                    timestamps = np.maximum.accumulate(nominal_times + jitter)
                    signal = np.sin(
                        2.0 * np.pi * expected_bpm / 60.0 * timestamps
                    ) + 0.12 * np.sin(2.0 * np.pi * 0.04 * timestamps)

                    processed = preprocess_signal(timestamps, signal)
                    estimate = estimate_respiratory_rate(
                        processed.timestamps, processed.p2
                    )

                    self.assertIsNotNone(estimate.bpm)
                    self.assertAlmostEqual(
                        estimate.bpm or 0.0, expected_bpm, delta=0.25
                    )

    def test_short_signal_does_not_produce_a_rate(self) -> None:
        timestamps = np.arange(0.0, 20.0, 0.1)
        signal = np.sin(2.0 * np.pi * 0.2 * timestamps)

        estimate = estimate_respiratory_rate(timestamps, signal)

        self.assertIsNone(estimate.bpm)

    def test_latest_short_segment_does_not_reuse_an_old_rate(self) -> None:
        earlier_times = np.arange(0.0, 90.0, 0.1)
        earlier_signal = np.sin(2.0 * np.pi * 0.2 * earlier_times)
        latest_times = np.arange(100.0, 115.0, 0.1)
        latest_signal = np.sin(2.0 * np.pi * 0.2 * latest_times)
        timestamps = np.concatenate((earlier_times, latest_times))
        signal = np.concatenate((earlier_signal, latest_signal))

        estimate = estimate_respiratory_rate(timestamps, signal)

        self.assertIsNone(estimate.bpm)


if __name__ == "__main__":
    unittest.main()
