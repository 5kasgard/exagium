"""Tests for worker/flowmap.py (queue S1-06). Run: python3 -m unittest worker/test_flowmap.py"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import flowmap  # noqa: E402


class TestFlowmap(unittest.TestCase):
    def test_module_under_80_lines(self):
        with open(os.path.join(HERE, "flowmap.py"), encoding="utf-8") as fh:
            lines = fh.readlines()
        self.assertLess(len(lines), 80)

    def test_failed_failed_pr_fixture_and_call_join(self):
        q = {
            "items": [
                {
                    "id": "X1",
                    "status": "done",
                    "runs": [
                        {"outcome": "failed", "worker": "worker-123"},
                        {"outcome": "failed", "worker": "worker-124"},
                        {"outcome": "pr", "worker": "worker-125"},
                    ],
                }
            ]
        }
        calls = [{"run": "worker-123", "usage": {"total_tokens": 500}}]
        res = flowmap.build(q, calls)
        self.assertEqual(res["loops"], ["X1"])
        self.assertEqual(res["transitions"][("failed", "failed")], 1)
        self.assertEqual(res["transitions"][("failed", "pr")], 1)
        self.assertEqual(res["per_item"]["X1"], {"attempts": 3, "calls": 1, "tokens": 500})

    def test_claim_events_skipped_and_shared_worker_deduped(self):
        q = {
            "items": [
                {
                    "id": "X2",
                    "status": "open",
                    "runs": [
                        {"outcome": "claim", "worker": "worker-123"},
                        {"outcome": "failed", "worker": "worker-123"},
                        {"outcome": "claim", "worker": "worker-124"},
                        {"outcome": "failed", "worker": "worker-124"},
                    ],
                }
            ]
        }
        calls = [
            {"run": "worker-123", "usage": {"prompt_tokens": 120, "completion_tokens": 30}},
            {"run": "worker-124", "usage": {"input_tokens": 80, "output_tokens": 20}},
        ]
        res = flowmap.build(q, calls)
        self.assertEqual(res["loops"], ["X2"])
        self.assertEqual(res["transitions"][("failed", "failed")], 1)
        self.assertEqual(res["per_item"]["X2"], {"attempts": 2, "calls": 2, "tokens": 250})

    def test_event_run_id_variants(self):
        self.assertEqual(flowmap.event_run_id("worker-123"), "123")
        self.assertEqual(flowmap.event_run_id("tier-claude-haiku-5-5-run456"), "456")
        self.assertEqual(flowmap.event_run_id("generator-run789"), "789")
        self.assertIsNone(flowmap.event_run_id("claude-haiku-5-5"))

    def test_main_cli_output_under_2kb(self):
        q = {
            "items": [
                {
                    "id": "X1",
                    "status": "done",
                    "runs": [
                        {"outcome": "failed", "worker": "worker-123"},
                        {"outcome": "failed", "worker": "worker-124"},
                        {"outcome": "pr", "worker": "worker-125"},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            qp = os.path.join(td, "queue.json")
            cp = os.path.join(td, "calls.jsonl")
            with open(qp, "w", encoding="utf-8") as fh:
                json.dump(q, fh)
            with open(cp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"run": "worker-123", "usage": {"total_tokens": 500}}) + "\n\n{bad json\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = flowmap.main(qp, cp)
        self.assertEqual(rc, 0)
        raw = buf.getvalue().strip()
        self.assertLess(len(raw.encode("utf-8")), 2048)
        out = json.loads(raw)
        self.assertEqual(out["loop_count"], 1)
        self.assertEqual(out["calls_per_finished_item"], 1.0)
        self.assertIn(["failed->failed", 1], out["top_transitions"])

    def test_summary_separates_drained_items_from_finished(self):
        q = {"items": [
            {"id": "X1", "status": "done", "runs": [{"outcome": "merged", "to": "done", "worker": "tier-claude"}]},
            {"id": "K228", "status": "done", "runs": [{"outcome": "failed", "worker": "worker-1"},
                                                      {"outcome": "decide_done", "to": "done", "worker": "drain-script-run99", "result": "closed by rule"}]},
        ]}
        s = flowmap.summary(q, [{"run": "worker-1", "usage": {"total_tokens": 100}}])
        self.assertEqual(s["finished_items"], 1)
        self.assertEqual(s["drained_items"], 1)
        self.assertEqual(s["raw_done_items"], 2)
        self.assertEqual(s["calls_per_finished_item"], 1.0)


if __name__ == "__main__":
    unittest.main()
