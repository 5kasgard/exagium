"""Record.graph/focus/conform/outward in worker/graph_q.py (GPT #291 on PR #828). Run: python3 -m unittest worker/test_graph_q_view.py"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import graph_q as G  # noqa: E402

Q = {"items": [
    {"id": "A", "status": "open", "kind": "fix", "title": "a", "blocked_by": ["F1", "GONE"], "split_from": "B",
     "touches": ["worker/x.py (note)", "router-runs:experiments/q54_cp/"],
     "runs": [{"at": "2026-12-01T00:00:00Z", "from": "open", "outcome": "claim", "to": "in progress"},
              {"at": "2026-12-01T01:00:00Z", "from": "in progress", "outcome": "failed", "to": "open"},
              {"at": "2026-12-02T00:00:00Z", "from": "open", "outcome": "claim", "to": "in progress"},
              {"at": "2026-12-02T01:00:00Z", "from": "in progress", "outcome": "failed", "to": "escalated"},
              {"at": "2026-12-03T00:00:00Z", "from": "escalated", "outcome": "note", "to": "escalated"},
              {"at": "2026-12-04T00:00:00Z", "outcome": "filed", "to": "open"},
              {"at": "2026-12-20T00:00:00Z", "from": "open", "outcome": "pr", "to": "review"}]},
    {"id": "B", "status": "done", "title": "b", "touches": ["transfer/meter.py"]},
    {"id": "C", "status": "open", "title": "c", "parent": "B", "touches": ["research/cards/x.md"]},
    {"id": "D", "status": "open", "title": "d"},
    {"id": "E", "status": "done", "title": "e", "generated_from": "B", "touches": ["worker/y.py"]},
    {"id": "G", "status": "open", "title": "g", "touches": ["transfer/", "branch settings: protect main"]}]}
F = [{"id": "F1", "status": "open", "claim": "c", "file": "worker/x.py", "queue": ["A details", "F9 nothing"]}]


class TestGraphView(unittest.TestCase):
    def setUp(self):
        self.r = G.Record(Q, F)
        self.g = self.r.graph()
        self.nodes = {n["id"]: n for n in self.g["nodes"]}

    def test_graph_types_states_raw_and_namespace(self):
        e = {(x["source"], x["relation"], x["target"]): x for x in self.g["edges"]}
        self.assertIn(("item:A", "blocked_by", "finding:F1"), e)   # a finding named as a blocker keeps its kind
        self.assertEqual(self.nodes["ref:GONE"]["state"], "unresolved")
        self.assertEqual(self.nodes["item:B"]["state"], "present")   # named before its own record is read
        self.assertEqual(self.nodes["path:worker/x.py"]["state"], "unchecked")
        t = e[("item:A", "touches", "path:experiments/q54_cp")]
        self.assertEqual((t["raw"], t["namespace"]), ("router-runs:experiments/q54_cp/", "router-runs"))
        self.assertEqual(e[("finding:F1", "carried_by", "item:A")]["raw"], "A details")
        self.assertEqual(self.nodes["ref:F9"]["state"], "unresolved")   # not typed as an item it may not be
        self.assertIn(("item:E", "generated_from", "item:B"), e)
        free = [x for x in self.g["edges"] if x["raw"] == "branch settings: protect main"][0]
        self.assertNotIn("namespace", free)   # free text before a colon is not a branch, and not a path either
        self.assertEqual(free["target"], "ref:branch settings: protect main")

    def test_focus_bounded_and_honest(self):
        f = self.r.focus("B")
        self.assertTrue(f["found"])
        self.assertEqual({(x["source"], x["relation"]) for x in f["edges"]},
                         {("item:A", "split_from"), ("item:C", "parent"), ("item:E", "generated_from"), ("item:B", "touches")})
        self.assertEqual(self.r.focus("B", limit=2)["truncated"], 2)
        self.assertGreater(len(self.r.focus("B", hops=2)["edges"]), 4)
        self.assertFalse(self.r.focus("NOPE")["found"])
        self.assertTrue(self.r.focus("GONE")["found"])   # an unresolved ref is still a node to focus on
        self.assertEqual(self.r.focus("router-runs:experiments/q54_cp/")["focus"], "path:experiments/q54_cp")
        self.assertEqual(self.r.focus_lines("NOPE"), ["path:NOPE: not in the record"])
        self.assertTrue(self.r.focus_lines("A")[0].startswith("item:A [open]: 6 links"))

    def test_conform_rebuilds_failures_and_separates_kinds(self):
        out = "\n".join(self.r.conform())
        self.assertIn("rules: current transitions.TABLE hash ", out)
        self.assertIn("4 conforms, moves", out)   # 2 claims, failed->open, then the 2nd failure -> escalated (MAX_FAILURES)
        self.assertIn("1 annotation (note)", out)
        self.assertIn("1 incomplete", out)
        self.assertIn("A run 7 2026-12-20T00:00: open + pr -> review (rules: none)", out)
        late = "\n".join(self.r.conform(since="2026-12-10"))
        self.assertNotIn("annotation", late)
        self.assertIn("1 no rule for (from, outcome)", late)

    def test_outward_labels_and_parent_disagreement(self):
        lab = {k: self.r.outward_label(i) for k, i in self.r.items.items()}
        self.assertEqual(lab, {"A": "mixed", "B": "outward", "C": "research", "D": "unknown", "E": "inward", "G": "mixed"})
        self.assertEqual(self.r.outward_label({"touches": ["transfer/"]}), "outward")   # v1 called a bare folder inward
        out = "\n".join(self.r.outward(since="2026-12-02"))
        self.assertIn(G.OUTWARD["version"], out)
        self.assertIn("A=mixed vs B=outward", out)
        self.assertIn("E=inward vs B=outward", out)
        self.assertIn("C=research vs B=outward", out)   # a card on an outside problem: the path rule cannot tell, so it is shown
        self.assertIn("mixed: items 2 all time (2 open); events in window 3", out)


if __name__ == "__main__":
    unittest.main()
