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

    def test_cost_factors_separated_and_usd_cold_start(self):
        from unittest import mock
        f = slot_select.cost_factors(
            ("nvidia", "m"),
            {("nvidia", "m"): {"latency_s": 340.0, "tokens_per_call": 32000, "ir_per_item": 50000.0}},
            slot="coder",
        )
        self.assertAlmostEqual(f["quota"], 1.0 / 1000.0)
        self.assertAlmostEqual(f["usd"], 0.0)
        self.assertAlmostEqual(f["latency"], 340.0 / slot_select.LATENCY_REF_S)
        self.assertAlmostEqual(f["tokens"], 32000.0 / slot_select.TOKEN_REF)
        self.assertAlmostEqual(f["compute"], 50000.0 / slot_select.IR_REF)
        with mock.patch.dict(slot_select.CAPS, {"usd_only_test": {"usd": 1.0}}):
            f_usd = slot_select.cost_factors(("usd_only_test", "m"))
            self.assertEqual(f_usd["quota"], 0.0)
            self.assertAlmostEqual(f_usd["usd"], slot_select.EST_USD / 1.0)
            self.assertAlmostEqual(slot_select.candidate_cost(("usd_only_test", "m")), slot_select.EST_USD)
        fast = ("nvidia", "fast")
        slow = ("nvidia", "slow")
        outcomes = {
            ("coder", "nvidia", "fast"): {"passes": 10, "fails": 0, "latency_s": 5.0, "tokens_per_call": 1000},
            ("coder", "nvidia", "slow"): {"passes": 10, "fails": 0, "latency_s": 340.0, "tokens_per_call": 32000},
        }
        ranked = slot_select.order("coder", [slow, fast], outcomes, random.Random(3), weights=slot_select.DEFAULT_WEIGHTS)
        self.assertEqual(ranked, [fast, slow])

    def test_effective_counts_decay_and_window(self):
        rec = {"history": [True] * 10 + [False] * 4}
        p_full, f_full = slot_select.effective_counts(rec)
        self.assertEqual((p_full, f_full), (10.0, 4.0))
        p_win, f_win = slot_select.effective_counts(rec, window=4)
        self.assertEqual((p_win, f_win), (0.0, 4.0))
        p_dec, f_dec = slot_select.effective_counts(rec, decay=0.5)
        self.assertGreater(f_dec, p_dec)

    def test_update_outcome_adapts_across_outage_and_recovery(self):
        out = {}
        good = ("nvidia", "nim")
        alt = ("groq", "alt")
        for _ in range(15):
            slot_select.update_outcome(out, "coder", good[0], good[1], True, decay=0.80, latency_s=12.0, tokens=4000)
            slot_select.update_outcome(out, "coder", alt[0], alt[1], True, decay=0.80, latency_s=10.0, tokens=4000)
        for _ in range(6):
            slot_select.update_outcome(out, "coder", good[0], good[1], False, decay=0.80, latency_s=340.0)
        self.assertLess(out[("coder", "nvidia", "nim")]["passes"], out[("coder", "nvidia", "nim")]["fails"])
        self.assertGreater(out[("coder", "nvidia", "nim")]["latency_s"], 50.0)
        ranked = slot_select.order("coder", [good, alt], out, random.Random(1), weights=slot_select.DEFAULT_WEIGHTS)
        self.assertEqual(ranked[0], alt)
        for _ in range(10):
            slot_select.update_outcome(out, "coder", good[0], good[1], True, decay=0.80, latency_s=12.0)
        self.assertGreater(out[("coder", "nvidia", "nim")]["passes"], out[("coder", "nvidia", "nim")]["fails"])

    def test_unselected_degraded_arm_recovers_under_partial_feedback(self):
        out = {}
        good, alt = ("nvidia", "nim"), ("groq", "alt")
        for _ in range(8):
            slot_select.update_outcome(out, "coder", good[0], good[1], False, decay=0.80, latency_s=340.0)
            slot_select.update_outcome(out, "coder", alt[0], alt[1], True, decay=0.80, latency_s=10.0)
        for _ in range(80):
            slot_select.update_outcome(out, "coder", alt[0], alt[1], True, decay=0.80, latency_s=10.0)
        rec = out[("coder", "nvidia", "nim")]
        self.assertLess(rec["fails"], 0.1)
        self.assertLessEqual(rec["latency_s"], slot_select.LATENCY_REF_S + 0.01)

    def test_factorized_api_failure_preserves_task_quality_and_low_latency(self):
        out = {}
        for _ in range(4):
            slot_select.update_outcome(out, "coder", "openrouter_paid", "ds", True, api_ok=True, decay=0.80, latency_s=25.0)
        slot_select.update_outcome(out, "coder", "openrouter_paid", "ds", False, api_ok=False, decay=0.80, latency_s=0.16)
        rec = out[("coder", "openrouter_paid", "ds")]
        self.assertGreater(rec["passes"], 2.0)
        self.assertEqual(rec["fails"], 0.0)
        self.assertAlmostEqual(rec["api_fails"], 1.0)
        self.assertAlmostEqual(rec["latency_s"], 25.0)


if __name__ == "__main__":
    unittest.main()
