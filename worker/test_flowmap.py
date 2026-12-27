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
    def test_module_under_103_lines(self):
        # was 80; the shared-call accounting (GPT #291) needs ~10 more lines, and an independent review found 80 was
        # forcing one-line tricks into it. Still a budget: grow it only with a reason.
        with open(os.path.join(HERE, "flowmap.py"), encoding="utf-8") as fh:
            lines = fh.readlines()
        self.assertLess(len(lines), 103)  # 102 measured after exposing the same row partition to trace_item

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
        self.assertEqual(res["per_item"]["X1"], {"attempts": 3, "calls": 1, "tokens": 500, "tokens_unknown_calls": 0})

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
        self.assertEqual(res["per_item"]["X2"], {"attempts": 2, "calls": 2, "tokens": 250, "tokens_unknown_calls": 0})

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
        self.assertEqual(s["calls_per_finished_item"], 0.0)   # the one call was on the drained item, not the finished one

    def test_shared_run_calls_counted_once_and_unknown_usage_not_zero(self):
        """GPT #291's control: two items on one tier run, 2 calls (one 20 tokens, one with no usage). The old join gave
        each item both calls and 20 tokens (4 calls, 40 tokens in total) from a ledger of 2 calls and 20 known tokens."""
        run = [{"outcome": "confirm", "worker": "tier-x-run123", "to": "done"}]
        q = {"items": [{"id": "A", "status": "done", "runs": run}, {"id": "B", "status": "done", "runs": run}]}
        calls = [{"run": "tier-x-123", "usage": {"total_tokens": 20}}, {"run": "tier-x-123"}]
        res = flowmap.build(q, calls)
        self.assertEqual(res["per_item"]["A"]["calls"] + res["per_item"]["B"]["calls"], 0)
        a = res["accounting"]
        self.assertEqual((a["ledger_rows"], a["attributed"], a["shared"], a["unmatched"], a["usage_unknown"],
                          a["shared_tokens_known"]), (2, 0, 2, 0, 1, 20))
        s = flowmap.summary(q, calls)
        self.assertEqual((s["joined_calls"], s["shared_calls"], s["ledger_rows"], s["usage_unknown_calls"]), (0, 2, 2, 1))

    def test_no_call_actors_do_not_share_a_run(self):
        """A drain or dispatch event in the same Actions run names another item but makes no calls: not a co-owner."""
        q = {"items": [{"id": "A", "status": "open", "runs": [{"outcome": "failed", "worker": "worker-55"}]},
                       {"id": "B", "status": "scheduled", "runs": [{"outcome": "dispatch", "worker": "experiment-dispatch-run55"}]},
                       {"id": "C", "status": "done", "runs": [{"outcome": "decide_done", "worker": "drain-script-run55"}]}]}
        res = flowmap.build(q, [{"run": "worker-55"}, {"run": "worker-55"}])
        self.assertEqual((res["per_item"]["A"]["calls"], res["accounting"]["shared"], res["accounting"]["duplicate_rows"]), (2, 0, 1))

    def test_calls_per_finished_item_counts_finished_items_only(self):
        q = {"items": [{"id": "D", "status": "done", "runs": [{"outcome": "merged", "to": "done", "worker": "worker-1"}]},
                       {"id": "O", "status": "open", "runs": [{"outcome": "failed", "worker": "worker-2"}]}]}
        s = flowmap.summary(q, [{"run": "worker-1"}, {"run": "worker-2"}, {"run": "worker-2", "x": 1}])
        self.assertEqual((s["joined_calls"], s["calls_per_finished_item"]), (3, 1.0))

    def test_buckets_reconcile_to_ledger_rows(self):
        q = {"items": [{"id": "A", "status": "done", "runs": [{"outcome": "merged", "worker": "worker-1"}]},
                       {"id": "B", "status": "open", "generated_from": "A", "runs": [{"outcome": "accept", "worker": "generator-run7"}]},
                       {"id": "C", "status": "open", "generated_from": "A", "runs": [{"outcome": "accept", "worker": "generator-run7"}]}]}
        calls = [{"run": "worker-1", "usage": {"input_tokens": 5}}, {"run": "worker-1", "usage": {}},
                 {"run": "gen-7"}, {"run": "worker-999"}, {"run": "no-id-here"}, {}, {"run": "classify-7"}, {"run": "tier-1"}]
        a = flowmap.build(q, calls)["accounting"]
        self.assertEqual((a["attributed"], a["shared"], a["unmatched"]), (2, 1, 5))
        self.assertEqual(a["attributed"] + a["shared"] + a["unmatched"], a["ledger_rows"])
        self.assertEqual((a["unmatched_no_run_id"], a["unmatched_no_event_in_run"], a["unmatched_no_item_writer"],
                          a["unmatched_writer_disagrees"]), (2, 1, 1, 1))
        self.assertEqual(flowmap.build(q, calls)["per_item"]["A"], {"attempts": 1, "calls": 2, "tokens": 5, "tokens_unknown_calls": 1})

    def test_mixed_subjob_run_like_r165(self):
        """GPT #299, run 49895348254: one Actions run held gen, split and classify calls, and only R165 (generated_from,
        no split_from) recorded an event (generator-run reject). Its 3 gen calls fit; the split and classify calls don't."""
        q = {"items": [{"id": "R165", "status": "parked", "generated_from": "K274",
                        "runs": [{"outcome": "reject", "worker": "generator-run49895348254"}]}]}
        calls = [{"run": "gen-49895348254"}] * 3 + [{"run": "split-49895348254"}] * 2 + [{"run": "classify-49895348254"}]
        res = flowmap.build(q, calls)
        a = res["accounting"]
        self.assertEqual(res["per_item"]["R165"]["calls"], 3)
        self.assertEqual((a["unmatched_writer_disagrees"], a["unmatched_no_item_writer"]), (2, 1))

    def test_attach_jobs_event_owns_no_split_calls(self):
        """generate.attach_jobs writes a generator-run event with no outcome on a source item; no split ran for it there."""
        q = {"items": [{"id": "L", "status": "open", "split_from": "P", "runs": [{"worker": "generator-run77", "from": "open", "to": "open"}]}]}
        s = flowmap.summary(q, [{"run": "split-77"}])
        self.assertEqual((s["joined_calls"], s["unmatched_by_reason"]["writer_disagrees"]), (0, 1))

    def test_gen_run_with_a_literature_attachment_is_shared(self):
        """GPT re-review of #855: a gen run drafts per source and gates them together. L got a literature attachment
        (outcome None), R was generated (generated_from S): either may own a gen call, so all 3 are shared, none on R."""
        q = {"items": [{"id": "L", "status": "open", "runs": [{"worker": "generator-run123", "from": "open", "to": "open"}]},
                       {"id": "R", "status": "proposed", "generated_from": "S",
                        "runs": [{"worker": "generator-run123", "outcome": "generated"}]}]}
        calls = [{"run": "gen-123", "usage": {"total_tokens": n}} for n in (10, 20, 30)]
        res = flowmap.build(q, calls)
        a = res["accounting"]
        self.assertEqual((res["per_item"]["R"]["calls"], res["per_item"]["L"]["calls"]), (0, 0))
        self.assertEqual((a["shared"], a["shared_tokens_known"], a["attributed"] + a["shared"] + a["unmatched"]), (3, 60, 3))
        alone = {"items": q["items"][:1]}   # an attachment alone: the run's gen calls are associated with it
        self.assertEqual(flowmap.build(alone, calls)["per_item"]["L"]["calls"], 3)

    def test_unrecorded_draft_is_still_associated_not_owned(self):
        """A source whose draft failed or was rejected as badly shaped writes no queue event (generate.json only), so the
        run's gen rows are associated with the one recorded item. That is why the label says association, not cost."""
        q = {"items": [{"id": "R", "status": "proposed", "generated_from": "S", "runs": [{"worker": "generator-run5", "outcome": "generated"}]}]}
        s = flowmap.summary(q, [{"run": "gen-5"}, {"run": "gen-5"}])
        self.assertEqual(s["joined_calls"], 2)
        self.assertIn("not exact ownership or a cost bound", s["attribution"])

    def test_split_move_like_k451(self):
        """GPT #299, run 51513766067: split moved K451 (split_from K116) through generate.move_all, so its event says
        generator-run; split calls fit it, gen calls don't (K451 has no generated_from)."""
        q = {"items": [{"id": "K451", "status": "open", "split_from": "K116",
                        "runs": [{"outcome": "accept", "worker": "generator-run51513766067"}]}]}
        res = flowmap.build(q, [{"run": "split-51513766067"}] * 2 + [{"run": "gen-51513766067"}])
        self.assertEqual((res["per_item"]["K451"]["calls"], res["accounting"]["unmatched_writer_disagrees"]), (2, 1))

    def test_known_tokens_none_when_unreported_and_call_tokens_compatible(self):
        self.assertIsNone(flowmap.known_tokens({"usage": {}}))
        self.assertIsNone(flowmap.known_tokens({"usage": {"total_tokens": True}}))
        self.assertEqual(flowmap.known_tokens({"usage": {"prompt_tokens": 0, "output_tokens": 3}}), 3)
        self.assertEqual(flowmap.call_tokens({}), 0)
        self.assertEqual(flowmap.call_tokens({"usage": {"total_tokens": 7.0}}), 7)


if __name__ == "__main__":
    unittest.main()
