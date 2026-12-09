import unittest

from runner.band import decide


class DecideTests(unittest.TestCase):
    def test_empty_honest_reports_even_with_control_outside(self):
        self.assertEqual(decide([], 99.0, (10.0, 20.0)), "report")

    def test_all_honest_inside_and_control_outside_enforces(self):
        self.assertEqual(decide([12.0, 15.0], 99.0, (10.0, 20.0)), "enforce")

    def test_one_honest_outside_reports(self):
        self.assertEqual(decide([12.0, 25.0], 99.0, (10.0, 20.0)), "report")

    def test_control_inside_reports(self):
        self.assertEqual(decide([12.0, 15.0], 15.0, (10.0, 20.0)), "report")


if __name__ == "__main__":
    unittest.main()
