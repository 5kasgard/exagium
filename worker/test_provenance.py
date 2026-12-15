"""Tests for worker/provenance.py (causal trace, loop triage, selector outcomes)."""
import contextlib
import io
import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import provenance  # noqa: E402
from router import slots  # noqa: E402


class TestProvenance(unittest.TestCase):
    def _fixture(self):
        queue = {
            "items": [
                {
                    "id": "K243",
                    "status": "done",
                    "origin": "generated",
                    "touches": ["store/build.py"],
                    "where": None,
                    "runs": [
                        {"at": "2026-12-13T12:52:00Z", "worker": "worker-101", "outcome": "claim", "result": "claimed"},
                        {"at": "2026-12-13T12:59:00Z", "worker": "worker-101", "outcome": "failed", "result": "no accepted edit"},
                        {"at": "2026-12-13T13:10:00Z", "worker": "worker-102", "outcome": "claim", "result": "claimed"},
                        {"at": "2026-12-13T13:20:00Z", "worker": "worker-102", "outcome": "failed", "result": "no accepted edit"},
                    ],
                },
                {
                    "id": "K208",
                    "status": "done",
                    "origin": "generated",
                    "touches": ["store/build.py"],
                    "where": "PR #473",
                    "runs": [
                        {"at": "2026-12-10T18:45:00Z", "worker": "worker-201", "outcome": "pr", "result": "opened PR #473"},
                        {"at": "2026-12-13T00:11:00Z", "worker": "pr-sync", "outcome": "decide_done", "result": "PR #473 merged to main as 70301ac"},
                    ],
                },
                {
                    "id": "R10",
                    "status": "done",
                    "origin": "generated",
                    "touches": ["research/cards/R10.md"],
                    "where": "research/cards/R10.md",
                    "runs": [
                        {"at": "2026-12-12T01:00:00Z", "worker": "worker-301", "outcome": "done", "result": "wrote R10"},
                    ],
                },
            ]
        }
        calls = [
            {"t": "2026-12-13T12:53:00Z", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b",
             "ok": False, "status": 0, "latency_s": 340.0, "usage": None, "run": "worker-101"},
            {"t": "2026-12-13T13:14:00Z", "engine": "openrouter_paid", "model": "deepseek/deepseek-v4.1-flash-1017",
             "ok": False, "status": 403, "latency_s": 0.25, "usage": None, "run": "worker-102"},
            {"t": "2026-12-10T18:41:00Z", "engine": "openrouter_paid", "model": "deepseek/deepseek-v4.1-flash-1017",
             "ok": True, "status": 200, "latency_s": 25.0, "usage": {"total_tokens": 12000, "cost": 0.005}, "run": "worker-201"},
            {"t": "2026-12-10T18:42:00Z", "engine": "groq", "model": "openai/gpt-oss-120b",
             "ok": True, "status": 200, "latency_s": 2.0, "usage": {"total_tokens": 2000}, "run": "worker-201"},
            {"t": "2026-12-12T00:55:00Z", "engine": "cloudflare", "model": "@cf/openai/gpt-oss-120b",
             "ok": True, "status": 200, "latency_s": 4.0, "usage": {"neurons": 300, "total_tokens": 1500}, "run": "worker-301"},
        ]
        return queue, calls

    def test_trace_item_detects_breaks_and_store_links(self):
        queue, calls = self._fixture()
        tr_bad = provenance.trace_item("K243", queue, calls)
        self.assertTrue(tr_bad["found"])
        self.assertIn("missing_where_on_done", tr_bad["breaks"])
        self.assertIn("failed_to_failed_loop", tr_bad["breaks"])
        self.assertIn("missing_slot_or_pr_on_call", tr_bad["breaks"])

        con = sqlite3.connect(":memory:")
        con.execute("create table edges(src text, rel text, dst text, source text, recorded_at text)")
        con.execute("create table contributions(id text, attribution_source text, finished_at text, summary text, file text)")
        con.execute("insert into edges values ('author:a', 'authored', 'pr:473', 'authors/log/x.json', '2026-12-13')")
        con.execute("insert into contributions values ('c1', 'owner-declared', '2026-12-13', 'PR #473 build', 'x.json')")
        tr_good = provenance.trace_item("K208", queue, calls, db=con)
        con.close()
        self.assertEqual(tr_good["prs"], ["473"])
        self.assertEqual(tr_good["merge_shas"], ["70301ac"])
        self.assertEqual(len(tr_good["store"]["edges"]), 1)
        self.assertNotIn("missing_where_on_done", tr_good["breaks"])
        self.assertNotIn("missing_store_lineage_or_contribution", tr_good["breaks"])

    def test_triage_loops_classifies_root_causes(self):
        queue, calls = self._fixture()
        tg = provenance.triage_loops(queue, calls, since="2026-12-12")
        self.assertEqual(tg["total_pairs"], 1)
        self.assertEqual(tg["by_cause"], {"http_403": 1})

    def test_selector_outcomes_feeds_slots_chain(self):
        queue, calls = self._fixture()
        # Add recent NVIDIA passes vs 403/failed deepseek so NVIDIA ranks first in coder
        for rid_num in range(400, 405):
            queue["items"].append({
                "id": f"K{rid_num}",
                "status": "done",
                "runs": [{"at": f"2026-12-14T00:0{rid_num-400}:00Z", "worker": f"worker-{rid_num}", "outcome": "pr"}],
            })
            calls.append({
                "t": f"2026-12-14T00:0{rid_num-400}:00Z",
                "engine": "nvidia",
                "model": "nvidia/nemotron-3-ultra-550b-a55b",
                "ok": True,
                "status": 200,
                "latency_s": 12.0,
                "usage": {"total_tokens": 5000},
                "run": f"worker-{rid_num}",
            })
        out = provenance.selector_outcomes(queue, calls, decay=0.80)
        self.assertIn("coder", out)
        self.assertIn("nvidia:nvidia/nemotron-3-ultra-550b-a55b", out["coder"])
        prev = os.environ.get("PAID_FALLBACK")
        os.environ["PAID_FALLBACK"] = "1"
        try:
            ranked = slots.chain("coder", outcomes=out, rng=random.Random(0))
            self.assertEqual(ranked[0], ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"))
        finally:
            if prev is None:
                os.environ.pop("PAID_FALLBACK", None)
            else:
                os.environ["PAID_FALLBACK"] = prev

    def test_cli_under_2kb(self):
        queue, calls = self._fixture()
        with tempfile.TemporaryDirectory() as td:
            qp = os.path.join(td, "q.json")
            cp = os.path.join(td, "c.jsonl")
            op = os.path.join(td, "outcomes.json")
            with open(qp, "w", encoding="utf-8") as fh:
                json.dump(queue, fh)
            with open(cp, "w", encoding="utf-8") as fh:
                for c in calls:
                    fh.write(json.dumps(c) + "\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = provenance.main(["--queue", qp, "--calls", cp, "--item", "K208", "--triage", "--outcomes-out", op])
            self.assertEqual(rc, 0)
            raw = buf.getvalue().strip()
            self.assertLess(len(raw.encode("utf-8")), 2048)
            parsed = json.loads(raw)
            self.assertEqual(parsed["trace"]["prs"], ["473"])
            self.assertTrue(os.path.isfile(op))


if __name__ == "__main__":
    unittest.main()
