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
        t = e[("item:A", "touches", "path:router-runs:experiments/q54_cp")]   # the branch is part of the node's identity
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
        self.assertEqual(self.r.focus("router-runs:experiments/q54_cp/")["focus"], "path:router-runs:experiments/q54_cp")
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
        self.assertEqual(lab, {"A": "mixed", "B": "outward", "C": "research", "D": "unknown", "E": "inward", "G": "outward"})
        self.assertEqual(self.r.outward_label({"touches": ["transfer/"]}), "outward")   # v1 called a bare folder inward
        out = "\n".join(self.r.outward(since="2026-12-02"))
        self.assertIn(G.OUTWARD["version"], out)
        self.assertIn("A=mixed vs B=outward", out)
        self.assertIn("E=inward vs B=outward", out)
        self.assertIn("C=research vs B=outward", out)   # a card on an outside problem: the path rule cannot tell, so it is shown
        self.assertIn("mixed: items 1 all time (1 open); events in window 3", out)


    def test_branch_notes_and_same_path_on_two_branches(self):
        """GPT #299: branch notes must not become paths or outward work, and one path on two branches is two nodes
        joined by a weak link that focus does not follow, so two items are not falsely two hops apart."""
        q = {"items": [{"id": "N", "status": "open", "touches": ["branch: refs/heads/foo", "branch: v1.2", "branch: transfer/test"]},
                       {"id": "X", "status": "open", "touches": ["branch-1:foo/bar.py"]},
                       {"id": "Y", "status": "open", "touches": ["branch-2:foo/bar.py"]}]}
        r = G.Record(q, [])
        g = r.graph()
        kinds = {n["id"]: n["kind"] for n in g["nodes"]}
        self.assertEqual(sorted(k for k in kinds if k.startswith("ref:")),
                         ["ref:branch: refs/heads/foo", "ref:branch: transfer/test", "ref:branch: v1.2"])
        self.assertEqual(r.outward_label(q["items"][0]), "unknown")
        self.assertIn("path:branch-1:foo/bar.py", kinds)
        self.assertIn("path:branch-2:foo/bar.py", kinds)
        weak = [e for e in g["edges"] if e["relation"] == "same_path_as"]
        self.assertEqual(len(weak), 1)
        self.assertNotIn("item:Y", {n["id"] for n in r.focus("X", hops=3, g=g)["nodes"]})
        self.assertIn("item:Y", {n["id"] for n in r.focus("X", hops=3, g=g, weak=True)["nodes"]})
        self.assertEqual(r.focus("foo/bar.py", g=g)["ambiguous"], ["path:branch-1:foo/bar.py", "path:branch-2:foo/bar.py"])
        self.assertIn("on several branches", r.focus_lines("foo/bar.py")[0])
        self.assertTrue(r.focus("branch-1:foo/bar.py", g=g)["found"])
        # GPT re-review: with main's foo/bar.py too, a bare path is still ambiguous; "path:foo/bar.py" picks main
        q["items"].append({"id": "M", "status": "open", "touches": ["foo/bar.py"]})
        r2 = G.Record(q, [])
        self.assertEqual(r2.focus("foo/bar.py", hops=0)["ambiguous"],
                         ["path:branch-1:foo/bar.py", "path:branch-2:foo/bar.py", "path:foo/bar.py"])
        self.assertTrue(r2.focus("path:foo/bar.py")["found"])
        self.assertNotIn("item:X", {n["id"] for n in r2.focus("path:foo/bar.py", hops=2)["nodes"]})
        self.assertEqual((r.focus("path:foo/bar.py")["focus"], r.focus("path:foo/bar.py")["found"]), ("path:foo/bar.py", False))
        # the older views keep branches apart too: no path X -> foo/bar.py -> Y, and a branch note writes no folder
        self.assertEqual(r.path("X", "Y"), ["no chain of 8 links or fewer between X and Y"])
        self.assertIn("none", r.file("transfer/test/a.py")[0])
        self.assertIn("X", r.file("branch-1:foo/bar.py")[0])


if __name__ == "__main__":
    unittest.main()
