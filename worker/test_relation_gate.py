"""Deterministic controls for the evidence-conditioned queue relation."""
import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

# split imports 'generate' via the worker path: patch the same module it calls.
from worker import split as SP
G = SP.G


def pair(outcome="accept"):
    code = {"id": "K1", "origin": "generated", "split_from": "P1", "status": "proposed",
            "code": {"experiment": "probe"}, "runs": []}
    run = {"id": "K2", "origin": "generated", "split_from": "P1", "status": "proposed",
           "experiment": {"name": "probe"}, "blocked_by": ["K1"], "touches": []}
    if outcome:
        to = G.T.next_status("proposed", outcome)
        code["status"] = to
        G.Q.event(code, "generator-runfixture", outcome, "proposed", to,
                  "decision model p=0.950; controls 0.990/0.010" if outcome == "accept"
                  else "decision model p=0.043; controls 0.995/0.002")
    return {"items": [code, run]}


def move(q, ids, derive, push=True):
    with mock.patch.object(G.Q, "sync"), mock.patch.object(G.Q, "load", return_value=q), \
         mock.patch.object(G.Q, "save"), mock.patch.object(G.Q, "commit_push", return_value=push):
        return G.move_derived("unused", ids, derive)


class EvidenceRelation(unittest.TestCase):
    def test_regate_rejected_source_after_drain(self):
        q = pair("reject")
        code, run = q["items"]
        G.Q.event(code, "drain-script-runfixture", "decide_done", "parked", "done", "closed by rule")
        code["status"] = "done"
        with mock.patch.object(G.Q, "sync"), mock.patch.object(G.Q, "load", return_value=q), \
             mock.patch.object(G.Q, "save"), mock.patch.object(G.Q, "commit_push", return_value=True):
            self.assertEqual(SP.regate("unused", mock.Mock(side_effect=AssertionError("no new gate call")), []),
                             [("K2", "reject")])
        ev = run["runs"][0]
        self.assertEqual(run["status"], "parked")
        self.assertNotIn("decision model p=", ev["result"])
        self.assertEqual([G.resolve_event(q, ref) for ref in ev["derived_from"]], code["runs"])

    def test_open_accept_and_reject(self):
        for outcome, state in (("accept", "open"), ("reject", "parked")):
            with self.subTest(outcome=outcome):
                q = pair(outcome)
                self.assertEqual(move(q, ["K2"], SP.paired_gate), [("K2", outcome)])
                run = q["items"][1]
                self.assertEqual(run["status"], state)
                self.assertTrue(run["touches"])
                self.assertEqual(G.resolve_event(q, run["runs"][0]["derived_from"][0]), q["items"][0]["runs"][0])

    def test_accepted_source_admin_done_abstains(self):
        q = pair()
        code, run = q["items"]
        G.Q.event(code, "drain-script-runfixture", "decide_done", "open", "done", "closed by rule")
        code["status"] = "done"
        self.assertEqual(move(q, ["K2"], SP.paired_gate), [])
        self.assertEqual(run["status"], "proposed")

    def test_verified_done_and_parked(self):
        for outcome, frm, to, expected in (("park", "open", "parked", "reject"),
                                           ("merged", "in progress", "done", "accept")):
            with self.subTest(outcome=outcome):
                q = pair()
                code, run = q["items"]
                if frm == "in progress":
                    G.Q.event(code, "worker-fixture", "claim", "open", frm, "claimed")
                G.Q.event(code, "worker-fixture", outcome, frm, to, "fixture")
                code["status"] = to
                self.assertEqual(move(q, ["K2"], SP.paired_gate), [("K2", expected)])
                self.assertEqual([G.resolve_event(q, r) for r in run["runs"][0]["derived_from"]], code["runs"])

    def test_invalid_pair_abstains(self):
        edits = [
            lambda c, r, q: c.update(origin="manual"),
            lambda c, r, q: r.update(blocked_by=["K1", "K3"]),
            lambda c, r, q: r.update(blocked_by=["K2"]),
            lambda c, r, q: r.update(blocked_by=["missing"]),
            lambda c, r, q: r.update(split_from="P2"),
            lambda c, r, q: c["code"].update(experiment="unrelated"),
            lambda c, r, q: c.update(runs=[]),
            lambda c, r, q: c["runs"][0].update(to="parked"),
            lambda c, r, q: c["runs"].append("broken"),
            lambda c, r, q: c["runs"].append(dict(c["runs"][0], outcome="reject", to="parked")),
            lambda c, r, q: c.update(status="parked"),
            lambda c, r, q: q["items"].append(copy.deepcopy(c)),
            lambda c, r, q: c["runs"].append({"outcome": "park"}),
            lambda c, r, q: c["runs"].append({"from": "open", "to": "review", "outcome": []}),
            lambda c, r, q: c["runs"].append({"from": "open", "to": "open", "outcome": "claim"}),
            lambda c, r, q: c["runs"].append({"from": "open", "to": "open", "outcome": "merged"}),
        ]
        for edit in edits:
            q = pair()
            code, run = q["items"]
            edit(code, run, q)
            self.assertEqual(move(q, ["K2"], SP.paired_gate), [])
            self.assertEqual(run["status"], "proposed")

    def test_multiple_sources_and_invalid_references(self):
        q = pair()
        second = copy.deepcopy(q["items"][0])
        second["id"] = "K3"
        q["items"].append(second)
        refs = [G.event_ref(i, 0) for i in (q["items"][0], second)]
        for invalid in ([], [refs[0], refs[0]], [dict(refs[0], ordinal=-1)],
                        [dict(refs[0], ordinal=True)], [dict(refs[0], item="missing")],
                        [dict(refs[0], sha256="changed")], [dict(refs[0], item="K2")]):
            self.assertEqual(move(q, ["K2"], lambda _q, _i: ("accept", "relation", invalid)), [])
        second["runs"][0]["result"] = "modified evidence"
        self.assertEqual(move(q, ["K2"], lambda _q, _i: ("accept", "relation", refs)), [])
        refs[1] = G.event_ref(second, 0)
        self.assertEqual(move(q, ["K2"], lambda _q, _i: ("accept", "relation", refs)), [("K2", "accept")])
        self.assertEqual(q["items"][1]["runs"][0]["derived_from"], refs)

    def test_retry_rederives_after_lost_push(self):
        q1, q2 = pair("accept"), pair("reject")
        with mock.patch.object(G.Q, "sync"), mock.patch.object(G.Q, "load", side_effect=[q1, q2]), \
             mock.patch.object(G.Q, "save"), mock.patch.object(G.Q, "commit_push", side_effect=[False, True]):
            self.assertEqual(G.move_derived("unused", ["K2"], SP.paired_gate), [("K2", "reject")])
        self.assertEqual(q2["items"][1]["status"], "parked")
        self.assertEqual(G.resolve_event(q2, q2["items"][1]["runs"][0]["derived_from"][0]), q2["items"][0]["runs"][0])

    def test_source_uncommitted_does_not_admit_run(self):
        q = pair(None)
        self.assertEqual(move(q, ["K2"], SP.paired_gate), [])
        self.assertEqual(q["items"][1]["status"], "proposed")

    def test_immediate_and_failed_proposal_push(self):
        parent = {"id": "P1", "title": "Measure probe", "kind": "build", "status": "open", "next": "Measure result",
                  "touches": ["experiments/probe.py"], "blocked_by": []}
        reply = json.dumps({"subitems": [{"title": "Measure the probe's result", "files": ["experiments/probe.py"],
                            "test": "experiments/test_experiments.py", "next": "Measure the probe using an isolated fixture.",
                            "experiment": "probe", "context": [], "new": False}]})
        for push in (True, False):
            q = {"items": [copy.deepcopy(parent)]}
            # An unsuccessful push is never reflected in the remote snapshot.
            remote = copy.deepcopy(q)
            def load(_wt):
                return q if push else copy.deepcopy(remote)
            with tempfile.TemporaryDirectory() as out, mock.patch.object(G.Q, "sync"), \
                 mock.patch.object(G.Q, "load", side_effect=load), mock.patch.object(G.Q, "save"), \
                 mock.patch.object(G.Q, "commit_push", return_value=push), \
                 mock.patch.object(SP, "repo_files", return_value=({"experiments/probe.py": 40}, ["experiments/test_experiments.py"])), \
                 mock.patch.object(SP, "candidates", return_value=[parent]), \
                 mock.patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(SP.run(out, os.path.dirname(G.HERE), out, ask=lambda _: reply,
                                       decide_fn=lambda pairs: ([.99, .01] + [.95] * (len(pairs) - 2), None)), 0)
                with open(os.path.join(out, "split.json")) as f:
                    report = json.load(f)[-1]
            if push:
                code, run = q["items"][1:]
                self.assertEqual((code["status"], run["status"]), ("open", "open"))
                self.assertEqual(G.resolve_event(q, run["runs"][0]["derived_from"][0]), code["runs"][0])
            else:
                self.assertEqual(report["made"], [])
                self.assertEqual(report["moved"], [])
