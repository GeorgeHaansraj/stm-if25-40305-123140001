import unittest

from app import _latest_valid_duration


class LiveDurationTests(unittest.TestCase):
    def test_brief_invalid_frame_does_not_reset_continuous_duration(self) -> None:
        samples = [(index / 10.0, 0.2) for index in range(101)]
        samples.extend(((10.1, None), (10.2, 0.2)))

        self.assertAlmostEqual(_latest_valid_duration(samples), 10.2)

    def test_long_loss_of_valid_signal_resets_duration(self) -> None:
        samples = [(index / 10.0, 0.2) for index in range(51)]
        samples.extend(((5.1, None), (5.6, None)))

        self.assertEqual(_latest_valid_duration(samples), 0.0)


if __name__ == "__main__":
    unittest.main()
