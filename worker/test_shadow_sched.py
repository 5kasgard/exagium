"""Tests for the pure shadow-scheduler lateness helpers (K226)."""
import datetime as dt
import unittest

from worker.shadow_sched import lateness_min, late_slots

UTC = dt.timezone.utc


def t(hour, minute=0):
    return dt.datetime(2024, 1, 1, hour, minute, tzinfo=UTC)


class LatenessMin(unittest.TestCase):
    def test_on_time_is_zero(self):
        self.assertEqual(lateness_min(t(10), t(10)), 0.0)

    def test_twelve_late(self):
        self.assertEqual(lateness_min(t(10), t(10, 12)), 12.0)

    def test_early_is_negative(self):
        self.assertLess(lateness_min(t(10), t(9, 50)), 0.0)

    def test_none_is_none(self):
        self.assertIsNone(lateness_min(t(10), None))


class LateSlots(unittest.TestCase):
    def test_counts_missing_and_late(self):
        d1, d2, d3 = t(10), t(11), t(12)
        starts = {d1: None, d2: t(11, 12), d3: t(12, 5)}
        self.assertEqual(late_slots([d1, d2, d3], starts), 2)


if __name__ == "__main__":
    unittest.main()
