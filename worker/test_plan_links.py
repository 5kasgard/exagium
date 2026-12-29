"""Native splitter relationship controls. No calls, queue writes or provider access."""
import copy
import datetime as dt
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from worker import split as SP

G, Q, PL, CJ = SP.G, SP.Q, SP.PL, SP.CJ
LINES = {"worker/generate.py": 100, "worker/classify.py": 100, "worker/other.py": 100,
         "experiments/probe.py": 40}
TESTS = ["worker/test_worker.py", "experiments/test_experiments.py"]


def node(key, requires=(), file="worker/generate.py", context=(), new=(), experiment=None):
    x = {"key": key, "requires": list(requires), "title": f"Implement computation {key}",
         "files": [file], "test": TESTS[1] if experiment else TESTS[0], "context": list(context),
         "new": list(new), "next": f"Implement declared computation for {key} and test it."}
    if experiment:
        x["experiment"] = experiment
    return x


def compile_nodes(nodes, limit=SP.MAX_SUB):
    return PL.compile_plan(nodes, lambda x, future: SP.check(x, LINES, TESTS, future), limit)


def parent(i="P1"):
    return {"id": i, "status": "open", "title": "Develop computational capability", "kind": "build",
            "next": "Investigate needed computational capability using real evidence", "blocked_by": [],
            "touches": ["worker/generate.py"], "value": "high"}


def generate(q, parents, raw, ps=None):
    calls = []
    def decide(pairs):
        calls.append(pairs)
        return (ps or [.99, .01] + [.95] * (len(pairs)-2)), None
    with tempfile.TemporaryDirectory() as out, mock.patch.object(SP, "candidates", return_value=parents), \
         mock.patch.object(SP, "repo_files", return_value=(LINES, TESTS)), \
         mock.patch.object(Q, "sync"), mock.patch.object(Q, "load", return_value=q), \
         mock.patch.object(Q, "save"), mock.patch.object(Q, "commit_push", return_value=True), \
         mock.patch("sys.stdout", new_callable=io.StringIO):
        self = SP.run(out, os.path.dirname(SP.HERE), out, ask=lambda _: json.dumps({"subitems": raw}), decide_fn=decide)
        assert self == 0
    return calls


def regate(q, decide):
    with mock.patch.object(Q, "sync"), mock.patch.object(Q, "load", return_value=q), \
         mock.patch.object(Q, "save"), mock.patch.object(Q, "commit_push", return_value=True), \
         mock.patch("sys.stdout", new_callable=io.StringIO):
        return SP.regate("fixture", decide, [])


def complete(code):
    Q.event(code, "worker-fixture", "claim", "open", "in progress", "claim")
    Q.event(code, "worker-fixture", "merged", "in progress", "done", "merged PR fixture")
    code["status"] = "done"


class NativePlanLinks(unittest.TestCase):
    def test_forward_reference_fan_in_and_context(self):
        raw = [node("consumer", ["producer", "other"], context=["worker/tool_gap.py"]),
               node("producer", file="worker/tool_gap.py", new=["worker/tool_gap.py"]),
               node("other", file="worker/other.py")]
        checked, reasons = compile_nodes(raw)
        self.assertEqual(reasons, [None] * 3)
        self.assertEqual(checked[0]["requires"], ["producer", "other"])
        self.assertEqual(checked[0]["required_context"], ["worker/tool_gap.py"])
        self.assertEqual(checked[1]["requires"], [])
        q = {"items": [parent()]}
        calls = generate(q, q["items"][:], raw)
        self.assertEqual([len(c) for c in calls], [4])  # controls and two roots only
        consumer, producer, other = q["items"][1:]
        self.assertEqual(consumer["blocked_by"], [producer["id"], other["id"]])
        self.assertEqual(consumer["requires_success"], consumer["blocked_by"])
        self.assertEqual([consumer["status"], producer["status"], other["status"]], ["proposed", "open", "open"])
        complete(producer)
        self.assertEqual(regate(q, mock.Mock(side_effect=AssertionError("still waiting"))), [])
        complete(other)
        calls = []
        def decide(pairs):
            calls.extend(pairs)
            return [.99, .01, .95], None
        self.assertEqual(regate(q, decide), [(consumer["id"], "accept")])
        self.assertIn("Declared successful prerequisites", calls[-1][0])
        refs = consumer["runs"][-1]["prerequisite_evidence"]
        self.assertEqual([G.resolve_event(q, r) for r in refs], [producer["runs"][-1], other["runs"][-1]])
        self.assertEqual([x["id"] for x in Q.ready(q, Q.now())], [consumer["id"]])
        # A later administrative settlement cannot release an already-open child.
        Q.event(producer, "drain-script-runfixture", "decide_done", "done", "done", "closed by rule: not success")
        self.assertEqual(Q.ready(q, Q.now()), [])

    def test_invalid_graph_atomic_and_legacy_individual(self):
        src = node("a", file="worker/tool_gap.py", new=["worker/tool_gap.py"])
        cases = [[src, node("a")], [src, node("b", ["unknown"])], [node("a", ["a"])],
                 [node("a", ["b"]), node("b", ["a"])], [src, node("b", ["a", "a"])],
                 [src, node("b", file="worker/tool_gap.py", new=["worker/tool_gap.py"])],
                 [src, node("b", ["a"], file="worker/nonexistent.py")],
                 [src, dict(node("b", ["a"]), context=123)],
                 [src, node("b", ["a"]), node("c"), node("d")]]
        for raw in cases:
            with self.subTest(raw=raw):
                checked, reasons = compile_nodes(raw)
                self.assertTrue(all(x is None for x in checked))
                self.assertTrue(all(reasons))
        old = [dict(node("legacy")), {"title": "bad"}]
        del old[0]["key"]; del old[0]["requires"]
        checked, reasons = compile_nodes(old)
        self.assertIsNotNone(checked[0])
        self.assertIsNone(checked[1])
        self.assertNotIn("requires", checked[0])

    def test_namespaced_keys_interleaved_pair_ids(self):
        raw = [node("dep", ["root"], file="experiments/probe.py", experiment="probe"),
               node("root", file="worker/other.py")]
        parents = [parent("P1"), parent("P2")]
        q = {"items": list(parents)}
        calls = generate(q, parents, raw)
        self.assertEqual([len(c) for c in calls], [4])
        for p in parents:
            dep, run, root = [i for i in q["items"] if i.get("split_from") == p["id"]]
            self.assertEqual(dep["blocked_by"], [root["id"]])
            self.assertEqual(run["blocked_by"], [dep["id"]])
            self.assertEqual((dep["status"], run["status"], root["status"]), ("proposed", "proposed", "open"))

    def test_retry_allocates_fresh_ids_and_keeps_gate_alignment(self):
        raw = [node("dep", ["root"], file="experiments/probe.py", experiment="probe"), node("root", file="worker/other.py")]
        p = parent()
        remote = {"items": [p]}
        staged = None
        attempts = 0
        def load(_):
            return copy.deepcopy(remote)
        def save(_, q):
            nonlocal staged
            staged = copy.deepcopy(q)
        def push(_, message):
            nonlocal remote, attempts
            if message.startswith("splitter:") and attempts == 0:
                attempts += 1
                remote["items"].append({"id": "K50", "status": "proposed", "title": "foreign"})
                return False
            remote = staged
            return True
        with tempfile.TemporaryDirectory() as out, mock.patch.object(SP, "candidates", return_value=[p]), \
             mock.patch.object(SP, "repo_files", return_value=(LINES, TESTS)), mock.patch.object(Q, "sync"), \
             mock.patch.object(Q, "load", side_effect=load), mock.patch.object(Q, "save", side_effect=save), \
             mock.patch.object(Q, "commit_push", side_effect=push), mock.patch("sys.stdout", new_callable=io.StringIO):
            SP.run(out, os.path.dirname(SP.HERE), out, ask=lambda _: json.dumps({"subitems": raw}),
                   decide_fn=lambda _: ([.99, .01, .95], None))
        foreign, dep, run, root = remote["items"][1:]
        self.assertEqual((foreign["id"], dep["id"], run["id"], root["id"]), ("K50", "K51", "K52", "K53"))
        self.assertEqual((foreign["status"], dep["status"], run["status"], root["status"]), ("proposed", "proposed", "proposed", "open"))
        self.assertEqual(dep["blocked_by"], [root["id"]])
        self.assertEqual(run["blocked_by"], [dep["id"]])

    def test_source_evidence_changed_during_gate(self):
        raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
        q = {"items": [parent()]}
        generate(q, q["items"][:], raw)
        dep, root = q["items"][1:]
        complete(root)
        def decide(_):
            root["runs"][-1]["result"] = "different completion evidence"
            return [.99, .01, .95], None
        self.assertEqual(regate(q, decide), [])
        self.assertEqual(dep["status"], "proposed")
        self.assertEqual(regate(q, lambda _: ([.99, .01, .95], None)), [(dep["id"], "accept")])

    def test_failure_propagates_and_replans_in_native_medium(self):
        # Reverse topology forces multiple rounds of witnessed propagation.
        raw = [node("leaf", ["middle"], file="experiments/probe.py", experiment="probe"),
               node("middle", ["root"]), node("root", file="worker/other.py")]
        p = parent()
        q = {"items": [p]}
        generate(q, [p], raw, ps=[.99, .01, .05])
        leaf, run, middle, root = q["items"][1:]
        moved = regate(q, mock.Mock(side_effect=AssertionError("no model for inherited rejection")))
        self.assertEqual({k for k, o in moved if o == "reject"}, {middle["id"], leaf["id"], run["id"]})
        for i in (leaf, run, middle):
            self.assertEqual(i["status"], "parked")
            self.assertIn("derived decision:", i["runs"][-1]["result"])
            self.assertTrue(all(G.resolve_event(q, ref) for ref in i["runs"][-1]["derived_from"]))
        self.assertIn(p, SP.candidates(q))
        import drain
        self.assertEqual({i for i, _ in drain.plan(q)}, {root["id"], middle["id"], leaf["id"], run["id"]})

    def test_manual_settlement_does_not_strand_mixed_or_transitive_dependents(self):
        for mixed in (True, False):
            raw = ([node("dep", ["root", "other"]), node("root"), node("other", file="worker/other.py")]
                   if mixed else [node("leaf", ["dep"]), node("dep", ["root"]), node("root")])
            p = parent()
            q = {"items": [p]}
            generate(q, [p], raw)
            if mixed:
                dep, root, other = q["items"][1:]
            else:
                leaf, dep, root = q["items"][1:]
            root["status"] = "done"
            Q.event(root, "owner", "decide_done", "open", "done", "administrative")
            no_gate = mock.Mock(side_effect=AssertionError("no model"))
            if mixed:
                self.assertEqual(regate(q, no_gate), [])
                complete(other)
            regate(q, no_gate)
            self.assertEqual(dep["status"], "parked")
            self.assertIn("without evidence of success", dep["runs"][-1]["result"])
            self.assertIn(Q.event_ref(root, len(root["runs"])-1), dep["runs"][-1]["derived_from"])
            if not mixed:
                self.assertEqual(leaf["status"], "parked")
            self.assertIn(p, SP.candidates(q))

    def test_ambiguous_closure_abstains(self):
        raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
        q = {"items": [parent()]}
        generate(q, q["items"][:], raw)
        dep, root = q["items"][1:]
        root["status"] = "done"
        self.assertEqual(PL.state(q, dep)[0], "waiting")
        Q.event(root, "owner", "decide_done", "open", "done", "manual close")
        self.assertEqual(PL.state(q, dep)[0], "settled")
        Q.event(root, "drain-script-runfixture", "decide_done", "done", "done", "closed by rule: failed")
        self.assertEqual(PL.state(q, dep)[0], "failed")

    def test_inconsistent_and_null_closures_do_not_admit(self):
        raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
        for mode in ("jump", "null", "false_confirm"):
            q = {"items": [parent()]}
            generate(q, q["items"][:], raw, ps=[.99, .01, .05] if mode == "jump" else None)
            dep, root = q["items"][1:]
            if mode == "jump":
                Q.event(root, "worker-fixture", "merged", "in progress", "done", "merged PR fixture")
            elif mode == "null":
                Q.event(root, "worker-fixture", "claim", "open", "in progress", "claimed")
                Q.event(root, "worker-fixture", "guard_blocked", "in progress", "escalated", "blocked")
                Q.event(root, "tier-fixture", "solved", "escalated", "done", "closed as a null result")
            else:
                Q.event(root, "worker-fixture", "claim", "open", "in progress", "claimed")
                Q.event(root, "worker-fixture", "unchanged", "in progress", "review", "unchanged")
                Q.event(root, "tier-fixture", "confirm", "review", "done", "unchanged confirmed; model: not merged PR #7")
            root["status"] = "done"
            no_gate = mock.Mock(side_effect=AssertionError("no eligible gate"))
            if mode == "jump":   # incoherent chain: still waits, nothing moves
                self.assertEqual(PL.state(q, dep)[0], "waiting")
                self.assertEqual(regate(q, no_gate), [])
                self.assertEqual(dep["status"], "proposed")
            else:   # coherent done without a success witness: never admitted, but not stranded
                self.assertEqual(PL.state(q, dep)[0], "settled")
                regate(q, no_gate)
                self.assertEqual(dep["status"], "parked")
                self.assertIn("without evidence of success", dep["runs"][-1]["result"])

    def test_other_normal_closures_settle_rather_than_strand(self):
        # review of #981 (2026-12-29): solved, achieved and a confirm by a non-tier actor
        # are coherent closures to done; before, they left the dependent proposed forever.
        for mode in ("solved", "achieved", "shift_confirm"):
            raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
            p = parent()
            q = {"items": [p]}
            generate(q, [p], raw)
            dep, root = q["items"][1:]
            if mode == "solved":
                Q.event(root, "worker-fixture", "claim", "open", "in progress", "claimed")
                Q.event(root, "worker-fixture", "guard_blocked", "in progress", "escalated", "blocked")
                Q.event(root, "claude-shift-fixture", "solved", "escalated", "done", "fixed by hand")
            elif mode == "achieved":
                Q.event(root, "split-fixture", "achieved", "open", "done", "outcomes met")
            else:
                Q.event(root, "worker-fixture", "claim", "open", "in progress", "claimed")
                Q.event(root, "worker-fixture", "unchanged", "in progress", "review", "unchanged")
                Q.event(root, "claude-shift-fixture", "confirm", "review", "done", "checked by hand")
            root["status"] = "done"
            self.assertEqual(PL.closure(root)[0], "settled", mode)
            regate(q, mock.Mock(side_effect=AssertionError("no model")))
            self.assertEqual(dep["status"], "parked", mode)
            self.assertIn(p, SP.candidates(q), mode)

    def test_later_administrative_close_keeps_success_witness(self):
        # review of #981: a done -> done decide_done after a real merge must not turn success into settled
        raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
        q = {"items": [parent()]}
        generate(q, q["items"][:], raw)
        dep, root = q["items"][1:]
        complete(root)
        Q.event(root, "owner", "decide_done", "done", "done", "tidy up")
        self.assertEqual(PL.closure(root)[0], "success")
        self.assertEqual(PL.state(q, dep)[0], "ready")
        self.assertEqual(regate(q, lambda _: ([.99, .01, .95], None)), [(dep["id"], "accept")])
        # a drain rule failure after a settlement still reads as failed, as before
        q2 = {"items": [parent()]}
        generate(q2, q2["items"][:], raw)
        dep2, root2 = q2["items"][1:]
        root2["status"] = "done"
        Q.event(root2, "owner", "decide_done", "open", "done", "manual close")
        Q.event(root2, "drain-script-runfixture", "decide_done", "done", "done", "closed by rule: failed")
        self.assertEqual(PL.closure(root2)[0], "failed")

    def test_claim_requires_same_evidence_as_accepted_gate(self):
        raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
        q = {"items": [parent()]}
        generate(q, q["items"][:], raw)
        dep, root = q["items"][1:]
        complete(root)
        Q.event(root, "worker-fixture", None, "done", "done", "annotation")
        self.assertEqual(regate(q, lambda _: ([.99, .01, .95], None)), [(dep["id"], "accept")])
        self.assertEqual([i["id"] for i in Q.ready(q, Q.now())], [dep["id"]])
        root["runs"][-2]["result"] = "different evidence after gate"
        self.assertEqual(PL.state(q, dep)[0], "ready")  # a valid closure still exists, not the one gated
        self.assertEqual(Q.ready(q, Q.now()), [])

    def test_native_pr_sync_and_tier_merge_witness(self):
        raw = [node("dep", ["root"]), node("root", file="worker/other.py")]
        for mode in ("sync", "tier", "wrong_pr", "closed"):
            q = {"items": [parent()]}
            generate(q, q["items"][:], raw)
            dep, root = q["items"][1:]
            Q.event(root, "worker-fixture", "claim", "open", "in progress", "claimed")
            Q.event(root, "worker-fixture", "pr", "in progress", "review", "pr",
                    where="https://github.com/5kasgard/exagium/pull/123")
            if mode == "tier":
                Q.event(root, "tier-fixture", "confirm", "review", "done", "tier (fixture): PR #123 merged; model: ok")
            elif mode == "closed":
                Q.event(root, "tier-fixture", "escalate", "review", "waiting on the owner", "owner-only: keyed-merge")
                Q.event(root, "pr-sync-run123", "park", "waiting on the owner", "parked",
                        "PR #123 closed without merging (found by pr-sync); the PR holds the reason")
            else:
                number = 124 if mode == "wrong_pr" else 123
                Q.event(root, "pr-sync-run123", "decide_done", "review", "done",
                        f"PR #{number} merged to main as abcdef0 (found by pr-sync)")
            root["status"] = "parked" if mode == "closed" else "done"
            expected = "failed" if mode == "closed" else "waiting" if mode == "wrong_pr" else "ready"
            self.assertEqual(PL.state(q, dep)[0], expected)
            if expected == "ready":
                self.assertEqual(regate(q, lambda _: ([.99, .01, .95], None)), [(dep["id"], "accept")])
            elif expected == "failed":
                self.assertEqual(regate(q, mock.Mock(side_effect=AssertionError("no model"))), [(dep["id"], "reject")])
            else:
                self.assertEqual(regate(q, mock.Mock(side_effect=AssertionError("no eligible gate"))), [])

    def test_missing_required_context_refused_before_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "worker").mkdir()
            for path in ("worker/generate.py", "worker/test_worker.py"):
                (root / path).write_text("# fixture\n")
            item = {"id": "K1", "title": "Use produced module", "next": "Check the actual produced module.",
                    "touches": ["worker/generate.py", "worker/test_worker.py"],
                    "code": {"files": ["worker/generate.py"], "test": "worker/test_worker.py",
                             "context": ["worker/tool_gap.py"], "required_context": ["worker/tool_gap.py"]}}
            ip = root / "item.json"; ip.write_text(json.dumps({"item": item}))
            out = root / "out"
            with self.assertRaisesRegex(SystemExit, "required producer context missing"):
                CJ.context(str(ip), tmp, str(out))
            self.assertFalse((out / "bundle.json").exists())
            (root / "worker/tool_gap.py").write_text("# produced context\n")
            self.assertEqual(CJ.context(str(ip), tmp, str(out)), 0)
            self.assertIn("# produced context", json.loads((out / "bundle.json").read_text())["prompt"])
