"""Tests for router/selector.py (queue S1-10). Run: python3 -m unittest router/test_selector.py"""
import os
import random
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from router import selector as slot_select  # noqa: E402


class TestSelectOrder(unittest.TestCase):
    def test_module_under_80_lines(self):
        with open(os.path.join(HERE, "selector.py"), encoding="utf-8") as fh:
            lines = fh.readlines()
        self.assertLess(len(lines), 80)

    def test_router_dir_on_sys_path_does_not_shadow_stdlib_select(self):
        subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys; sys.path.insert(0, 'router'); import subprocess, select; assert hasattr(select, 'select')"],
            cwd=REPO,
            check=True,
        )

    def test_cheaper_equal_pass_rate_goes_first(self):
        a = ("nvidia", "cheap")
        b = ("nvidia", "dear")
        outcomes = {
            ("coder", "nvidia", "cheap"): {"passes": 9, "fails": 1, "cost": 0.5},
            ("coder", "nvidia", "dear"): {"passes": 9, "fails": 1, "cost": 1.0},
        }
        ranked = slot_select.order("coder", [b, a], outcomes, random.Random(42))
        self.assertEqual(ranked, [a, b])

    def test_unobserved_candidate_explores_sometimes(self):
        known = ("nvidia", "known")
        fresh = ("groq", "fresh")
        outcomes = {
            known: {"passes": 9, "fails": 1, "cost": 1.0},
            fresh: {"cost": 1.0},
        }
        rng = random.Random(0)
        firsts = [slot_select.order("drafter", [known, fresh], outcomes, rng)[0] for _ in range(200)]
        fresh_wins = sum(1 for x in firsts if x == fresh)
        self.assertGreater(fresh_wins, 0)
        self.assertLess(fresh_wins, 200)

    def test_free_pool_cap_share_costs(self):
        self.assertAlmostEqual(slot_select.candidate_cost(("nvidia", "m")), 1.0 / 1000.0)
        self.assertAlmostEqual(slot_select.candidate_cost(("groq", "m")), 1.0 / 500.0)
        self.assertAlmostEqual(
            slot_select.candidate_cost(("cloudflare", "m"), {("cloudflare", "m"): {"neurons_per_call": 250}}),
            250.0 / 5000.0,
        )
        self.assertAlmostEqual(
            slot_select.candidate_cost(("openrouter_paid", "m"), {("openrouter_paid", "m"): {"usd_per_call": 0.005}}),
            0.005 / 0.25,
        )

    def test_dict_candidates_and_outcome_key_formats(self):
        c1 = {"pool": "groq", "model": "m1", "extra": 1}
        c2 = {"pool": "openrouter_paid", "model": "m2", "usd_per_call": 0.01}
        outcomes = {
            "reader": {"groq:m1": {"passes": 8, "fails": 2}},
            "openrouter_paid:m2": {"passes": 8, "fails": 2},
        }
        ranked = slot_select.order("reader", [c2, c1], outcomes, random.Random(7))
        self.assertIs(ranked[0], c1)
        self.assertIs(ranked[1], c2)


if __name__ == "__main__":
    unittest.main()
