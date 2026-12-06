"""Unit tests for router.workers.cards (P20a)."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from router.workers import cards
from router.workers.cards import (
    DECLARED_LIMITS,
    build_cards,
    check_request,
    main,
    measure_calls,
    wilson_interval,
)


class TestDeclaredLimitsAudit(unittest.TestCase):
    def test_every_non_none_limit_has_non_empty_source(self):
        self.assertGreater(len(DECLARED_LIMITS), 0)
        for (pool, model), limits in DECLARED_LIMITS.items():
            self.assertTrue(pool and model)
            for field, entry in limits.items():
                self.assertIn("value", entry, f"{pool}:{model}.{field} missing value")
                self.assertIn("source", entry, f"{pool}:{model}.{field} missing source")
                if entry["value"] is not None:
                    self.assertIsInstance(entry["source"], str, f"{pool}:{model}.{field} source must be str")
                    self.assertTrue(entry["source"].strip(), f"{pool}:{model}.{field} source must be non-empty")

    def test_p5_nemotron_truncation_evidence_recorded(self):
        nem = DECLARED_LIMITS[("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")]
        self.assertIsNone(nem["max_output_tokens"]["value"])
        self.assertEqual(nem["default_max_tokens"]["value"], 16000)
        self.assertIn("16000", nem["truncation_evidence"]["value"])
        self.assertIn("2026-11-19", nem["truncation_evidence"]["source"])

    def test_caller_default_max_tokens_does_not_block_higher_calls(self):
        bundle = build_cards()
        haiku_card = next(
            c for c in bundle["cards"]
            if c["pool"] == "anthropic" and c["model"] == "claude-haiku-5-5"
        )
        # worker/split.py calls anthropic_call with max_tokens=4000 (> default 2000)
        self.assertIsNone(check_request(haiku_card, 1000, 4000))


class TestWilsonInterval(unittest.TestCase):
    def test_zero_of_zero(self):
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_zero_of_ten(self):
        lo, hi = wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775328, places=6)

    def test_ten_of_ten(self):
        lo, hi = wilson_interval(10, 10)
        self.assertAlmostEqual(lo, 0.7224672, places=6)
        self.assertEqual(hi, 1.0)

    def test_eight_of_ten(self):
        lo, hi = wilson_interval(8, 10)
        self.assertAlmostEqual(lo, 0.4901625, places=6)
        self.assertAlmostEqual(hi, 0.9433181, places=6)

    def test_invalid_counts_raise(self):
        with self.assertRaises(ValueError):
            wilson_interval(-1, 5)
        with self.assertRaises(ValueError):
            wilson_interval(6, 5)


class TestMeasureCalls(unittest.TestCase):
    def test_mixed_pools_malformed_lines_latency_and_truncations(self):
        lines = [
            "",
            "   ",
            "{not valid json",
            json.dumps(["not", "a", "dict"]),
            json.dumps({"engine": "nvidia", "model": "m1"}),  # ok defaults False, status unknown
            json.dumps({
                "engine": "nvidia", "model": "m1", "ok": True, "status": 200,
                "latency_s": 1.0, "prompt_chars": 1200, "finish_reason": "stop",
            }),
            json.dumps({
                "engine": "nvidia", "model": "m1", "ok": True, "status": 200,
                "latency_s": 3.0, "prompt_chars": 4500, "finish_reason": "length",
            }),
            json.dumps({
                "engine": "nvidia", "model": "m1", "ok": False, "status": 429,
                "latency_s": 2.0, "prompt_chars": 9999,
            }),
            json.dumps({
                "engine": "groq", "model": "m2", "ok": True, "status": 200,
                "elapsed_s": 0.5, "usage": {"prompt_chars": 800}, "truncated": True,
            }),
            json.dumps({"engine": "", "model": "m2", "ok": True}),  # missing engine -> skipped
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "calls.jsonl"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = measure_calls([p])

        self.assertEqual(res["skipped"], 3)
        nv = res["by_worker"][("nvidia", "m1")]
        self.assertEqual(nv["calls"], 4)
        self.assertEqual(nv["ok"], 2)
        self.assertEqual(nv["errors"], 2)
        self.assertAlmostEqual(nv["ok_rate"], 0.5)
        self.assertEqual(nv["truncations"], 1)
        self.assertEqual(nv["max_prompt_chars_ok"], 4500)
        self.assertEqual(nv["error_codes"], {"429": 1, "unknown": 1})
        self.assertAlmostEqual(nv["latency_p50_s"], 2.0)
        self.assertAlmostEqual(nv["latency_p95_s"], 2.9)

        gq = res["by_worker"][("groq", "m2")]
        self.assertEqual(gq["calls"], 1)
        self.assertEqual(gq["truncations"], 1)
        self.assertEqual(gq["max_prompt_chars_ok"], 800)
        self.assertAlmostEqual(gq["latency_p50_s"], 0.5)
        self.assertAlmostEqual(gq["latency_p95_s"], 0.5)


class TestBuildCardsAndCheckRequest(unittest.TestCase):
    def test_build_cards_determinism_and_pool_cap_inheritance(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "calls.jsonl"
            p.write_text(
                "\n".join([
                    json.dumps({"engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b",
                                "ok": True, "status": 200, "latency_s": 1.2, "prompt_chars": 3200}),
                    json.dumps({"engine": "openrouter", "model": "perplexity/pplx-decider-v1.3:free",
                                "ok": True, "status": 200, "latency_s": 0.4}),
                ]) + "\n",
                encoding="utf-8",
            )
            b1 = build_cards([p])
            b2 = build_cards([p])
        self.assertEqual(json.dumps(b1, sort_keys=True), json.dumps(b2, sort_keys=True))
        nem_card = next(
            c for c in b1["cards"]
            if c["pool"] == "nvidia" and c["model"] == "nvidia/nemotron-3-ultra-550b-a55b"
        )
        self.assertEqual(nem_card["measured_safe_prompt_chars"], 3200)
        cf_card = next(c for c in b1["cards"] if c["pool"] == "cloudflare")
        self.assertIsNone(cf_card["measured_safe_prompt_chars"])
        pplx_card = next(
            c for c in b1["cards"]
            if c["pool"] == "openrouter" and c["model"] == "perplexity/pplx-decider-v1.3:free"
        )
        self.assertEqual(pplx_card["declared"]["daily_calls_cap"]["value"], 500)
        self.assertIn("worker/ledger.py", pplx_card["declared"]["daily_calls_cap"]["source"])

    def test_check_request_fits_and_exceeds(self):
        card = {
            "pool": "test",
            "model": "m",
            "declared": {
                "context_tokens": {"value": 1000, "source": "test:ctx"},
                "max_output_tokens": {"value": 250, "source": "test:out"},
            },
        }
        # (2100 + 2) // 3 + 250 = 700 + 250 = 950 <= 1000 -> allowed
        self.assertIsNone(check_request(card, 2100, 250))

        # Exceeds max_output_tokens
        msg_out = check_request(card, 100, 251)
        self.assertIsNotNone(msg_out)
        self.assertIn("251", msg_out)
        self.assertIn("250", msg_out)
        self.assertIn("test:out", msg_out)

        # Exceeds context_tokens: (2400 + 2) // 3 + 201 = 800 + 201 = 1001 > 1000
        msg_ctx = check_request(card, 2400, 201)
        self.assertIsNotNone(msg_ctx)
        self.assertIn("1001", msg_ctx)
        self.assertIn("1000", msg_ctx)
        self.assertIn("test:ctx", msg_ctx)

    def test_check_request_uses_k180_fits_context_contract(self):
        class _FakeEngines:
            @staticmethod
            def fits_context(prompt_chars, max_tokens, context_tokens):
                est = (prompt_chars + 2) // 3 + max_tokens
                if est > context_tokens:
                    return f"estimated {est} tokens > context {context_tokens}"
                return None

        card = {
            "pool": "test",
            "model": "m",
            "declared": {
                "context_tokens": {"value": 1000, "source": "test:ctx"},
                "max_output_tokens": {"value": None, "source": None},
            },
        }
        with mock.patch.object(cards, "_engines", _FakeEngines()):
            self.assertIsNone(check_request(card, 2100, 250))
            err = check_request(card, 2400, 201)
            self.assertIsNotNone(err)
            self.assertIn("1001", err)
            self.assertIn("test:ctx", err)

    def test_check_request_none_limits_and_negative_errors(self):
        card = {
            "pool": "test",
            "model": "m",
            "declared": {
                "context_tokens": {"value": None, "source": None},
                "max_output_tokens": {"value": None, "source": None},
            },
        }
        self.assertIsNone(check_request(card, 100_000, 50_000))
        with self.assertRaises(ValueError):
            check_request(card, -1, 10)
        with self.assertRaises(ValueError):
            check_request(card, 10, -1)
        with self.assertRaises(ValueError):
            check_request(card, True, 10)
        bad_ctx_card = {
            "pool": "test",
            "model": "m",
            "declared": {"context_tokens": {"value": -5, "source": "bad"}},
        }
        with self.assertRaises(ValueError):
            check_request(bad_ctx_card, 10, 10)

    def test_cli_isolated_json(self):
        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            [sys.executable, "-I", "router/workers/cards.py", "--json"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertIn("cards", data)
        self.assertEqual(data["skipped"], 0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(["--json"]), 0)
        self.assertIn("cards", json.loads(buf.getvalue()))


class TestJoinAttempts(unittest.TestCase):
    def test_two_calls_for_one_attempt_summed(self):
        graded = [
            {"attempt": {"id": "a1", "other": "data"}},
            {"attempt": {"id": "a2"}},
        ]
        costs = [
            {"attempt_id": "a1", "cost": 0.01},
            {"attempt_id": "a1", "cost": 0.02},
            {"attempt_id": "a2", "cost": 0.05},
        ]
        res = cards.join_attempts(graded, costs)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["attempt"]["id"], "a1")
        self.assertEqual(res[0]["cost"], 0.03)
        self.assertEqual(res[0]["matched_calls"], 2)
        self.assertEqual(res[1]["attempt"]["id"], "a2")
        self.assertEqual(res[1]["cost"], 0.05)
        self.assertEqual(res[1]["matched_calls"], 1)

    def test_unmatched_attempt_gets_cost_none(self):
        graded = [{"attempt": {"id": "a1"}}, {"attempt": {"id": "a99"}}]
        costs = [{"attempt_id": "a1", "cost": 0.01}]
        res = cards.join_attempts(graded, costs)
        self.assertEqual(res[0]["cost"], 0.01)
        self.assertEqual(res[0]["matched_calls"], 1)
        self.assertIsNone(res[1]["cost"])
        self.assertEqual(res[1]["matched_calls"], 0)

    def test_call_with_no_cost_does_not_count_as_zero(self):
        graded = [{"attempt": {"id": "a1"}}]
        costs = [
            {"attempt_id": "a1", "cost": 0.01},
            {"attempt_id": "a1", "cost": None},
            {"attempt_id": "a1", "cost": 0.02},
        ]
        res = cards.join_attempts(graded, costs)
        # Only non-None costs are summed; None costs are ignored, not treated as 0
        self.assertEqual(res[0]["cost"], 0.03)
        # matched_calls counts all matched records including those with None cost
        self.assertEqual(res[0]["matched_calls"], 3)

    def test_attempt_with_no_id_is_not_joined(self):
        graded = [
            {"attempt": {"id": "a1"}},
            {"attempt": {}},  # no id
            {"attempt": {"id": None}},
            {"attempt": {"id": ""}},
        ]
        costs = [
            {"attempt_id": "a1", "cost": 0.01},
            {"attempt_id": "", "cost": 0.02},  # empty string id in costs
        ]
        res = cards.join_attempts(graded, costs)
        self.assertEqual(res[0]["cost"], 0.01)
        self.assertEqual(res[0]["matched_calls"], 1)
        # All attempts without a valid id get cost None and matched_calls 0
        for r in res[1:]:
            self.assertIsNone(r["cost"])
            self.assertEqual(r["matched_calls"], 0)

    def test_empty_inputs(self):
        self.assertEqual(cards.join_attempts([], []), [])
        self.assertEqual(cards.join_attempts([{"attempt": {"id": "a1"}}], []), [
            {"attempt": {"id": "a1"}, "cost": None, "matched_calls": 0}
        ])
        self.assertEqual(cards.join_attempts([], [{"attempt_id": "a1", "cost": 0.01}]), [])


if __name__ == "__main__":
    unittest.main()
