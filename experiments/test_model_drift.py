import json
import os
import tempfile
import unittest

from experiments import model_drift


def _rec(t, engine, model, ok=True, status=200, latency_s=1.0):
    return {
        "t": t,
        "engine": engine,
        "model": model,
        "ok": ok,
        "status": status,
        "latency_s": latency_s,
    }


class TestDriftMonitor(unittest.TestCase):
    def test_ok_rate_collapse_flagged(self):
        base = [_rec("2026-11-18T10:00:00Z", "nvidia", "openai/gpt-oss-120b", True, 200, 1.5) for _ in range(10)]
        ev = [_rec("2026-11-20T10:00:00Z", "nvidia", "openai/gpt-oss-120b", False, 410, 0.08) for _ in range(10)]
        m = model_drift.DriftMonitor().fit(base)
        rep = m.report(ev)
        info = rep["nvidia|openai/gpt-oss-120b"]
        self.assertTrue(info["flagged"])
        self.assertTrue(any(r.startswith("ok_rate_drop") for r in info["reasons"]))
        self.assertFalse(any(r.startswith("latency_shift") for r in info["reasons"]))
        self.assertEqual(info["eval"]["status_counts"], {"410": 10})

    def test_stable_model_not_flagged(self):
        base = [_rec("2026-11-18T10:00:00Z", "cf", "m1", True, 200, 2.0 + 0.1 * (i % 3)) for i in range(20)]
        ev = [_rec("2026-11-20T10:00:00Z", "cf", "m1", i != 0, 200 if i != 0 else 429, 2.1 + 0.1 * (i % 3)) for i in range(20)]
        m = model_drift.DriftMonitor().fit(base)
        rep = m.report(ev)
        self.assertFalse(rep["cf|m1"]["flagged"])
        self.assertEqual(rep["cf|m1"]["reasons"], [])

    def test_small_n_not_falsely_flagged(self):
        base_small = [_rec("2026-11-18T10:00:00Z", "cf", "tiny-base", True, 200, 1.0) for _ in range(3)]
        ev_small_base = [_rec("2026-11-20T10:00:00Z", "cf", "tiny-base", False, 500, 0.2) for _ in range(10)]

        base_ok = [_rec("2026-11-18T10:00:00Z", "cf", "tiny-eval", True, 200, 1.0) for _ in range(10)]
        ev_small = [_rec("2026-11-20T10:00:00Z", "cf", "tiny-eval", False, 500, 0.2) for _ in range(3)]

        m = model_drift.DriftMonitor().fit(base_small + base_ok)
        rep = m.report(ev_small_base + ev_small)
        self.assertFalse(rep["cf|tiny-base"]["flagged"])
        self.assertIn("insufficient_baseline_n", rep["cf|tiny-base"]["note"])
        self.assertFalse(rep["cf|tiny-eval"]["flagged"])

    def test_latency_shift_on_ok_calls_flagged(self):
        base = [_rec("2026-11-18T10:00:00Z", "groq", "m2", True, 200, 1.0 + 0.05 * (i % 3)) for i in range(20)]
        ev = [_rec("2026-11-20T10:00:00Z", "groq", "m2", True, 200, 3.5 + 0.1 * (i % 3)) for i in range(20)]
        m = model_drift.DriftMonitor().fit(base)
        rep = m.report(ev)
        info = rep["groq|m2"]
        self.assertTrue(info["flagged"])
        self.assertTrue(any(r.startswith("latency_shift") for r in info["reasons"]))
        self.assertGreater(info["lat_ratio"], 2.0)
        self.assertGreater(info["z_lat"], 3.5)

    def test_fast_failures_do_not_corrupt_ok_latency_baseline(self):
        # Mix fast 500s into baseline; ok-call median should remain ~5.0s, not be dragged down.
        base = (
            [_rec("2026-11-18T10:00:00Z", "nv", "m3", True, 200, 5.0 + 0.1 * (i % 3)) for i in range(10)]
            + [_rec("2026-11-18T10:05:00Z", "nv", "m3", False, 500, 0.05) for _ in range(10)]
        )
        ev = [_rec("2026-11-20T10:00:00Z", "nv", "m3", True, 200, 5.2 + 0.1 * (i % 3)) for i in range(15)]
        m = model_drift.DriftMonitor().fit(base)
        rep = m.report(ev)
        self.assertAlmostEqual(rep["nv|m3"]["baseline"]["latency_ok"]["median"], 5.1, places=1)
        self.assertFalse(rep["nv|m3"]["flagged"])


class TestRuleAndReplay(unittest.TestCase):
    def _fake_result(self, flagged_keys, dates=None):
        dates = dates or ["2026-11-18", "2026-11-19", "2026-11-20"]
        models = {k: {"flagged": True, "reasons": ["ok_rate_drop"]} for k in flagged_keys}
        return {"status": "ok", "dates": dates, "models": models}

    def test_rule_holds_target_and_at_most_one_other(self):
        v0 = model_drift.rule(self._fake_result([model_drift.TARGET_KEY]))
        self.assertEqual(v0["verdict"], "holds")
        v1 = model_drift.rule(self._fake_result([model_drift.TARGET_KEY, "groq|m"]))
        self.assertEqual(v1["verdict"], "holds")

    def test_rule_fails_when_target_missed(self):
        v = model_drift.rule(self._fake_result(["groq|m"]))
        self.assertEqual(v["verdict"], "fails")

    def test_rule_fails_when_more_than_one_false_flag(self):
        v = model_drift.rule(self._fake_result([model_drift.TARGET_KEY, "a|1", "b|2"]))
        self.assertEqual(v["verdict"], "fails")

    def test_rule_invalid_when_fewer_than_three_days(self):
        v1 = model_drift.rule({"status": "invalid", "reason": "need >= 3 distinct UTC days", "dates": ["2026-11-18", "2026-11-19"]})
        self.assertEqual(v1["verdict"], "invalid")
        v2 = model_drift.rule(self._fake_result([model_drift.TARGET_KEY], dates=["2026-11-18", "2026-11-19"]))
        self.assertEqual(v2["verdict"], "invalid")

    def test_end_to_end_synthetic_jsonl_replay(self):
        records = []
        # Days 1-2 baseline
        for day in ("2026-11-18", "2026-11-19"):
            for i in range(6):
                records.append(_rec(f"{day}T12:0{i}:00Z", "nvidia", "openai/gpt-oss-120b", True, 200, 2.0))
                records.append(_rec(f"{day}T13:0{i}:00Z", "cloudflare", "@cf/openai/gpt-oss-120b", True, 200, 3.0))
        # Day 3 eval: nvidia gpt-oss-120b returns 410, cloudflare stays healthy
        for i in range(8):
            records.append(_rec(f"2026-11-20T12:0{i}:00Z", "nvidia", "openai/gpt-oss-120b", False, 410, 0.05))
            records.append(_rec(f"2026-11-20T13:0{i}:00Z", "cloudflare", "@cf/openai/gpt-oss-120b", True, 200, 3.1))

        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            for r in records:
                tf.write(json.dumps(r) + "\n")
            path = tf.name

        old_env = os.environ.get("EXAGIUM_CALLS_JSONL")
        try:
            os.environ["EXAGIUM_CALLS_JSONL"] = path
            res = model_drift.run()
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["baseline_dates"], ["2026-11-18", "2026-11-19"])
            self.assertEqual(res["eval_dates"], ["2026-11-20"])
            verdict = model_drift.rule(res)
            self.assertEqual(verdict["verdict"], "holds")
        finally:
            if old_env is None:
                os.environ.pop("EXAGIUM_CALLS_JSONL", None)
            else:
                os.environ["EXAGIUM_CALLS_JSONL"] = old_env
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
