"""Tests for runner/band.py: the band decision is report for every case but an honest-in, control-out band."""

import unittest

from runner.band import decide


class DecideBand(unittest.TestCase):
    def test_empty_honest_control_outside_reports(self):
        self.assertEqual(decide([], 2.0, (1.0, 1.5)), "report")

    def test_all_honest_inside_control_outside_enforces(self):
        self.assertEqual(decide([1.1, 1.2], 2.0, (1.0, 1.5)), "enforce")

    def test_one_honest_outside_reports(self):
        self.assertEqual(decide([1.1, 2.0], 3.0, (1.0, 1.5)), "report")

    def test_control_inside_reports(self):
        self.assertEqual(decide([1.1], 1.2, (1.0, 1.5)), "report")


if __name__ == "__main__":
    unittest.main()
