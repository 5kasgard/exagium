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
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from router import slots  # noqa: E402
from worker import provenance  # noqa: E402


class TestProvenance(unittest.TestCase):
    def test_process_formulation_changes_procedure_when_catalogue_changes(self):
        from worker import process_formulation as pf, repo_index as ri
        sources = {"worker/a.py": b"pass", "worker/b.py": b"pass",
                   "worker/test_a.py": b"from worker import a"}
        claims = b'{"untested":["worker/a.py","worker/b.py"]}'
        expected = {"kind": "contradictions", "paths": {"worker/a.py": ["worker/test_a.py"]}}
        verify = lambda raw: json.loads(raw) == expected
        rank = lambda recipe: len(recipe["steps"])
        limits = dict(max_bytes=50000, max_states=40, max_events=40)
        roots = ri.reference_process_inputs(claims, sources)
        bulk = ri.reference_process_operators()
        spec = [{"operator": op.name, "revision": op.revision}
                for op in bulk if op.name != "bulk-read"]
        incremental = pf.select_operators(bulk, json.loads(json.dumps(spec)))
        with self.assertRaisesRegex(ValueError, "unavailable or changed"):
            pf.select_operators(bulk, [{"operator": "unknown", "revision": "v1"}])
        results = []
        for ops in (bulk, incremental):
            search = ri.formulate_reference_process(
                claims, sources, verify, rank, operators=ops, max_probes=5000, **limits)
            self.assertEqual(search["status"], "saturated")
            recipe = search["recipes"][0]
            self.assertEqual(json.loads(pf.replay(recipe, roots, ops, verify, **limits)), expected)
            results.append(recipe)
        self.assertEqual(len(results[0]["steps"]), 4)
        self.assertEqual(len(results[1]["steps"]), 6)
        with self.assertRaisesRegex(ValueError, "unavailable or changed"):
            pf.replay(results[0], roots, incremental, verify, **limits)
        from dataclasses import replace
        changed = [replace(op, revision="different") for op in bulk]
        with self.assertRaisesRegex(ValueError, "unavailable or changed"):
            pf.replay(results[0], roots, changed, verify, **limits)
        changed_roots = ri.reference_process_inputs(claims, dict(sources, **{"worker/test_a.py": b"pass"}))
        with self.assertRaisesRegex(ValueError, "input scope"):
            pf.replay(results[0], changed_roots, bulk, verify, **limits)
        with self.assertRaisesRegex(ValueError, "independent verification"):
            pf.replay(results[0], changed_roots, bulk, verify, exact=False, **limits)
        empty = pf.formulate(roots, bulk, verify, rank, max_probes=0, **limits)
        self.assertEqual((empty["status"], empty["recipes"]), ("probe_budget", []))
        tiny = pf.formulate(roots, bulk, verify, rank, max_probes=100,
                            max_bytes=sum(map(len, roots)), max_states=40, max_events=40)
        self.assertEqual((tiny["status"], tiny["recipes"]), ("retention_budget", []))

    def test_process_formulation_ordered_multi_input_and_new_scope(self):
        from worker import process_formulation as pf
        ops = [pf.Operator("join", "v1", 2, lambda d: d[0] != d[1], lambda d: b"".join(d))]
        limits = dict(max_bytes=20, max_states=10, max_events=10)
        verify = lambda raw: raw == b"ba"
        search = pf.formulate((b"a", b"b"), ops, verify, lambda r: len(r["steps"]),
                              max_probes=10, **limits)
        recipe = search["recipes"][0]
        self.assertEqual(recipe["steps"][0]["inputs"], [1, 0])
        self.assertEqual(pf.replay(recipe, (b"c", b"d"), ops, lambda x: x == b"dc",
                                   exact=False, **limits), b"dc")
        tampered = json.loads(json.dumps(recipe))
        tampered["steps"][0]["inputs"] = [-1, 0]
        with self.assertRaisesRegex(ValueError, "invalid recipe input"):
            pf.replay(tampered, (b"a", b"b"), ops, verify, **limits)

    def test_process_formulation_rejects_oversized_candidate_not_feasible_sibling(self):
        from worker import process_formulation as pf
        def applicable(data):
            return data == (b"a",)
        ops = [pf.Operator("grow", "v1", 1, applicable, lambda d: b"x" * 1024),
               pf.Operator("direct", "v1", 1, applicable, lambda d: b"z")]
        for catalogue in (ops, list(reversed(ops))):
            result = pf.formulate((b"a",), catalogue, lambda x: x == b"z",
                                  lambda recipe: len(recipe["steps"]),
                                  max_bytes=3, max_states=5, max_events=5, max_probes=10)
            self.assertEqual(result["status"], "retention_budget")
            self.assertEqual(result["retention_rejections"], 1)
            self.assertEqual(result["recipes"][0]["steps"][0]["operator"], "direct")

    def test_investigation_purpose_from_data_reuse_and_non_json_output(self):
        from worker import investigation as I, process_formulation as P
        from dataclasses import replace
        # Another interpretation of a byte-oriented observation, with no AST or
        # lexical vocabulary and no caller-supplied goal answer.
        def propose(observation, context):
            return [{"purpose": observation["relation"], "scope": P.digest(context)}] if observation.get("relation") == "reverse" else []
        def prepare(question, observation, context):
            ops = [P.Operator("reverse", "v1", 1, lambda d: len(d[0]) > 1, lambda d: d[0][::-1])]
            # Independent index-based calculation, not the candidate callable.
            expected = bytes(context[len(context) - i - 1] for i in range(len(context)))
            return (context,), ops, lambda d: d == expected, lambda r: len(r["steps"])
        adapter = I.Interpretation("byte-relation", "v1", propose, prepare, lambda q, raw: [])
        observation = {"relation": "reverse"}
        limits = dict(max_probes=50, max_bytes=100, max_states=12, max_events=12)
        q1, _ = I.questions(observation, b"ab", (adapter,))[0]
        a = I.investigate(q1, adapter, observation, b"ab", [], limits=limits)
        self.assertEqual((a["status"], a["method"]), ("verified", "formulate"))
        q2, _ = I.questions(observation, b"cd", (adapter,))[0]
        b = I.investigate(q2, adapter, observation, b"cd", [a], limits=limits)
        self.assertEqual((b["method"], b["verified_replay_operations"]), ("reuse", 1))
        self.assertNotEqual(a["output_sha256"], b["output_sha256"])
        self.assertEqual(b["attempts"][0]["record"], a["record_sha256"])
        self.assertEqual(I.questions({"relation": "unknown"}, b"cd", (adapter,)), [])
        with self.assertRaisesRegex(ValueError, "no longer derived"):
            I.investigate(q1, adapter, observation, b"cd", [a], limits=limits)
        # A changed operator is not silently replayed; formulate against the
        # currently authorised catalogue and independent goal.
        def changed(question, observation, context):
            roots, ops, verify, rank = prepare(question, observation, context)
            return roots, [replace(op, revision="v2") for op in ops], verify, rank
        updated = replace(adapter, prepare=changed)
        c = I.investigate(q2, updated, observation, b"cd", [a], limits=limits)
        self.assertEqual((c["method"], c["attempts"][0]["outcome"]), ("formulate", "operator_changed"))
        too_small = I.investigate(q2, adapter, observation, b"cd", [], limits=dict(limits, max_probes=0))
        self.assertEqual(too_small["status"], "unresolved")
        self.assertNotIn("recipe", too_small)
        tampered = dict(a, output_sha256="wrong")
        self.assertFalse(I.compatible(q2, tampered))

    def test_investigation_zero_step_replay_consumes_allowance(self):
        from worker import investigation as I, process_formulation as P
        verified = []
        def propose(observation, context):
            return [{"purpose": "identity-when-equal", "scope": P.digest(context)}]
        def prepare(question, observation, context):
            def verify(output):
                verified.append(output)
                return output == observation["expect"]
            return (context,), [], verify, lambda r: len(r["steps"])
        adapter = I.Interpretation("identity", "v1", propose, prepare, lambda q, raw: [])
        limits = dict(max_probes=5, max_bytes=100, max_states=10, max_events=10)
        previous = []
        for raw in (b"a", b"b", b"c"):
            observation = {"expect": raw}
            q, _ = I.questions(observation, raw, (adapter,))[0]
            previous.append(I.investigate(q, adapter, observation, raw, [], limits=limits))
        observation = {"expect": b"z"}
        q, _ = I.questions(observation, b"d", (adapter,))[0]
        verified.clear()
        result = I.investigate(q, adapter, observation, b"d", previous,
                               limits=dict(limits, max_probes=0))
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(len(verified), 1) # only fresh root consideration
        self.assertTrue(all(a["outcome"] == "probe_budget" for a in result["attempts"]))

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
                "where": f"PR #{rid_num}",
                "runs": [
                    {"at": f"2026-12-14T00:0{rid_num-400}:00Z", "worker": f"worker-{rid_num}", "outcome": "pr"},
                    {"at": f"2026-12-14T00:1{rid_num-400}:00Z", "worker": "tier-claude-haiku-5-5-run99", "outcome": "confirm"},
                ],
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
        self.assertGreater(out["coder"]["nvidia:nvidia/nemotron-3-ultra-550b-a55b"]["passes"], 2.0)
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

    def test_closure_taxonomy_claim_checker_and_strict_attribution(self):
        # 1. Closure taxonomy separates admin_drained, superseded, null_result, verified
        q = {"items": [
            {"id": "K228", "status": "done", "runs": [{"worker": "worker-1", "outcome": "failed"}, {"worker": "drain-script-run99", "outcome": "decide_done", "result": "closed by rule: failed sub-item"}]},
            {"id": "K195", "status": "done", "runs": [{"worker": "claude-shift", "outcome": "solved", "result": "Superseded by PR #438"}]},
            {"id": "R102", "status": "done", "runs": [{"worker": "tier-claude-haiku-5-5", "outcome": "solved", "result": "null result: 0 claims"}]},
            {"id": "K50", "status": "done", "where": "PR #50", "runs": [{"worker": "worker-50", "outcome": "pr"}, {"worker": "tier-claude-haiku-5-5", "outcome": "confirm"}]},
            {"id": "K51", "status": "done", "runs": [{"worker": "worker-51", "outcome": "pr"}, {"worker": "tier-claude-haiku-5-5", "outcome": "redo"}, {"worker": "drain-script", "outcome": "decide_done", "result": "closed by rule: redo"}]},
            {"id": "K52", "status": "done", "where": "PR #52", "runs": [{"worker": "worker-52", "outcome": "pr", "arm": "two", "chosen": "second"}, {"worker": "tier-claude-haiku-5-5", "outcome": "merged"}]},
            {"id": "K53", "status": "done", "where": "PR #53", "runs": [{"worker": "worker-53", "outcome": "pr"}, {"worker": "tier-claude-haiku-5-5", "outcome": "merged"}]},
        ]}
        self.assertEqual(provenance.classify_closure(q["items"][0]), "admin_drained")
        self.assertEqual(provenance.classify_closure(q["items"][1]), "superseded")
        self.assertEqual(provenance.classify_closure(q["items"][2]), "null_result")
        self.assertEqual(provenance.classify_closure(q["items"][3]), "verified")
        rcls = provenance.classify_worker_runs(q)
        self.assertTrue(rcls["50"]["verified_pass"])
        self.assertFalse(rcls["51"]["verified_pass"])
        self.assertTrue(rcls["51"]["technical_output"])
        self.assertEqual(rcls["52"]["chosen"], "second")

        # 2. Separate claim_checker from reader on research runs
        rcalls = [
            {"t": "2026-12-14T01:00:00Z", "engine": "cloudflare", "model": "@cf/openai/gpt-oss-120b", "ok": True, "run": "worker-60"},
            {"t": "2026-12-14T01:00:10Z", "engine": "openrouter", "model": "perplexity/pplx-decider-v1.3:free", "ok": False, "run": "worker-60"},
            {"t": "2026-12-14T01:00:20Z", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "run": "worker-60"},
            {"t": "2026-12-14T01:00:30Z", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "run": "worker-60"},
        ]
        self.assertEqual([provenance.infer_slot(c, rcalls, "R60") for c in rcalls],
                         ["reader", "decider", "claim_checker", "claim_checker"])

        # 3. Attribution respects chosen='second' and skips ambiguous dual-ok arm='two' without chosen
        cs_52 = [
            {"t": "2026-12-14T02:00:00Z", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "run": "worker-52"},
            {"t": "2026-12-14T02:01:00Z", "engine": "openrouter_paid", "model": "deepseek/deepseek-v4.1-flash-1017", "ok": True, "run": "worker-52"},
        ]
        a52 = provenance.attribute_run_calls(cs_52, rcls["52"], "K52")
        self.assertEqual([x["credit"] for x in a52], [False, True])
        cs_53 = [
            {"t": "2026-12-14T03:00:00Z", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "run": "worker-53"},
            {"t": "2026-12-14T03:01:00Z", "engine": "openrouter_paid", "model": "deepseek/deepseek-v4.1-flash-1017", "ok": True, "run": "worker-53"},
        ]
        a53 = provenance.attribute_run_calls(cs_53, rcls["53"], "K53")
        self.assertEqual([x["credit"] for x in a53], [False, False])
        self.assertEqual([x["ambiguous"] for x in a53], [True, True])
        out = provenance.selector_outcomes(q, cs_52 + cs_53, decay=1.0)
        self.assertAlmostEqual(out["coder"]["openrouter_paid:deepseek/deepseek-v4.1-flash-1017"]["passes"], 1.0)
        self.assertAlmostEqual(out["coder"]["nvidia:nvidia/nemotron-3-ultra-550b-a55b"]["fails"], 1.0)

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


    def _admission_fixture(self):
        import copy
        import datetime as dt
        from pathlib import Path
        from worker import admission_probe

        source = json.loads((Path(REPO) / "experiments/admission_counterfactual/recorded.snapshot").read_text())
        by = {i["id"]: i for i in source["items"]}
        target = copy.deepcopy(by["K517"])
        target["status"] = "open"
        return admission_probe, by, target, dt.datetime.fromisoformat(source["as_of"])

    def test_admission_counterfactual_recorded_q103(self):
        import copy
        from unittest.mock import patch

        probe, by, target, now = self._admission_fixture()
        loader = {**by["K515"], "status": "open"}
        actual = {"items": [target, loader]}
        dependent = {"items": [{**target, "blocked_by": ["K515"]}, loader]}
        drained = {"items": [{**target, "blocked_by": ["K515"]}, by["K515"]]}
        merged = {"items": [{**target, "blocked_by": ["K496"]}, by["K496"]]}
        missing = {"items": [{**target, "blocked_by": ["MISSING"]}]}
        snapshots = (actual, dependent, drained, merged, missing)
        before_bytes = json.dumps(snapshots, sort_keys=True)
        original = copy.deepcopy(snapshots)
        with patch("socket.create_connection", side_effect=AssertionError("network")), \
                patch("subprocess.run", side_effect=AssertionError("process")), \
                patch("builtins.open", side_effect=AssertionError("file IO")):
            observed = [probe.compare(actual, q, "K517", now) for q in snapshots]
            self.assertEqual(observed, [probe.compare(actual, q, "K517", now) for q in snapshots])
        self.assertEqual(snapshots, original)
        self.assertEqual(json.dumps(snapshots, sort_keys=True), before_bytes)
        self.assertEqual([r["after"]["item"]["ready"] for r in observed], [True, False, True, True, False])
        self.assertIn("K517", observed[1]["no_longer_ready"])
        self.assertEqual(observed[2]["after"]["item"]["blockers"][0]["closure_class"], "admin_drained")
        self.assertEqual(observed[3]["after"]["item"]["blockers"][0]["closure_class"], "verified")
        self.assertEqual(observed[4]["after"]["item"]["blockers"], [
            {"id": "MISSING", "present": False, "status": None, "closure_class": None}])
        self.assertEqual(sum(provenance.classify_closure(i) == "admin_drained" for i in by.values()), 6)

    def test_admission_counterfactual_live_claim(self):
        probe, by, target, now = self._admission_fixture()
        target = {**target, "blocked_by": ["K496"]}
        held = {**by["K515"], "status": "in progress", "claimed_by": "worker-test",
                "lease_until": "2026-12-28T01:00:00Z"}
        expired = {**held, "lease_until": "2026-12-27T23:00:00Z"}
        before = {"items": [target, by["K496"], held]}
        after = {"items": [target, by["K496"], expired]}
        r = probe.compare(before, after, "K517", now)
        self.assertFalse(r["before"]["item"]["ready"])
        self.assertTrue(r["after"]["item"]["ready"])
        self.assertIn("K517", r["newly_ready"])

    def test_admission_counterfactual_invalid_and_missing(self):
        probe, by, target, now = self._admission_fixture()
        present, missing = {"items": [target]}, {"items": []}
        r = probe.compare(present, missing, "K517", now)
        self.assertFalse(r["after"]["item"]["present"])
        self.assertFalse(r["after"]["item"]["ready"])
        self.assertIn("K517", r["no_longer_ready"])
        with self.assertRaises(ValueError):
            probe.compare({"items": [target, target]}, missing, "K517", now)
        with self.assertRaises(ValueError):
            probe.compare(present, missing, "K517", now.replace(tzinfo=None))
        with self.assertRaises(ValueError):
            probe.compare({}, missing, "K517", now)
        with self.assertRaises(ValueError):
            probe.compare(present, missing, "", now)
        for bad in ("K515", {"K515": True}, [""], [515], None):
            with self.subTest(blockers=bad), self.assertRaises(ValueError):
                probe.compare({"items": [{**target, "blocked_by": bad}]}, missing, "K517", now)


    def test_state_session_branches_q103(self):
        from worker.state_session import Session
        probe, by, target, now = self._admission_fixture()
        baseline = {"items": [target, *(row for iid, row in by.items() if iid != target["id"])]}
        def encode(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        raw = encode(baseline)
        # Test-specific retention budget; not a proposed operational cap.
        session = Session(max_bytes=len(raw) * 32, max_states=64, max_events=64)
        root = session.capture(raw)
        copied = session.copy(root)
        fresh, = session.apply((), "independent construction", lambda _: (encode(baseline),))
        self.assertEqual(root.sha256, copied.sha256)
        self.assertEqual(root.sha256, fresh.sha256)
        self.assertNotEqual(root, copied)
        self.assertNotEqual(root, fresh)
        self.assertEqual(session.retained_bytes, len(raw))

        def alternatives(data):
            q = json.loads(data[0])
            ids = [row["id"] for row in q["items"] if row["id"] != target["id"]]
            return tuple(encode({"items": [
                {**row, "blocked_by": [bid]} if row["id"] == target["id"] else row
                for row in q["items"]]}) for bid in ids)
        branches = session.apply((root,), "caller-generated alternatives", alternatives)
        self.assertEqual(len(branches), len(by) - 1)
        branch_event = session.events[-1]
        self.assertEqual(branch_event.inputs, (root.ordinal,))
        self.assertEqual(branch_event.outputs, tuple(b.ordinal for b in branches))
        results = []
        for branch in branches:
            def compare(data):
                return (encode(probe.compare(json.loads(data[0]), json.loads(data[1]), target["id"], now)),)
            evaluated, = session.apply((root, branch), "existing admission comparison", compare)
            self.assertEqual(session.events[-1].inputs, (root.ordinal, branch.ordinal))
            self.assertEqual(json.loads(session.read(evaluated)),
                             probe.compare(baseline, json.loads(session.read(branch)), target["id"], now))
            results.append(evaluated)
        self.assertEqual(session.read(root), raw)
        all_refs = (root, copied, fresh, *branches, *results)
        self.assertEqual(session.state_count, len(all_refs))
        self.assertEqual(session.retained_bytes, sum(len(p) for p in set(session.read(r) for r in all_refs)))

    def test_state_session_representation_loss(self):
        from runner import records
        from worker.state_session import Session
        probe, by, target, now = self._admission_fixture()
        target = {**target, "blocked_by": ["K515"]}
        original = {"items": [target, by["K515"]]}
        def encode(obj):
            return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        raw = encode(original)
        session = Session(max_bytes=len(raw) * 32 + 65536, max_states=16, max_events=16)
        source = session.capture(raw)

        def to_db(data):
            q = json.loads(data[0])
            db = sqlite3.connect(":memory:")
            try:
                db.execute("CREATE TABLE items (ordinal INTEGER PRIMARY KEY, payload TEXT)")
                db.executemany("INSERT INTO items VALUES (?,?)",
                               [(i, encode(row).decode()) for i, row in enumerate(q["items"])])
                db.commit()
                return (db.serialize(),)
            finally:
                db.close()

        def from_db(data):
            db = sqlite3.connect(":memory:")
            try:
                db.deserialize(data[0])
                return (encode({"items": [json.loads(r[0]) for r in
                                          db.execute("SELECT payload FROM items ORDER BY ordinal")]}),)
            finally:
                db.close()

        sql, = session.apply((source,), "caller SQLite representation", to_db)
        restored, = session.apply((sql,), "caller decode", from_db)
        self.assertEqual(json.loads(session.read(restored)), original)
        self.assertEqual(session.read(restored), raw)
        self.assertNotEqual(restored.ordinal, source.ordinal)
        unchanged = probe.compare(original, json.loads(session.read(restored)), target["id"], now)
        self.assertEqual(unchanged["before"], unchanged["after"])
        payloads = [session.read(source), session.read(sql)]
        self.assertEqual(records.unpack(records.pack(payloads), count=2), payloads)

        def discard_history(data):
            q = json.loads(data[0])
            for row in q["items"]:
                if row["id"] == "K515":
                    row.pop("runs", None)
            return (encode(q),)
        lossy, = session.apply((restored,), "caller projection omitting history", discard_history)
        comparison = probe.compare(original, json.loads(session.read(lossy)), target["id"], now)
        self.assertEqual(comparison["before"]["ready"], comparison["after"]["ready"])
        self.assertEqual(comparison["before"]["item"]["blockers"][0]["closure_class"], "admin_drained")
        self.assertEqual(comparison["after"]["item"]["blockers"][0]["closure_class"], "verified")
        self.assertNotEqual(lossy.sha256, source.sha256)

    def test_state_session_retention_controls(self):
        from worker.state_session import Session, StateRef
        from unittest.mock import patch
        session = Session(max_bytes=4, max_states=5, max_events=6)
        with patch("builtins.open", side_effect=AssertionError("IO")), \
                patch("subprocess.run", side_effect=AssertionError("process")), \
                patch("socket.create_connection", side_effect=AssertionError("network")):
            a = session.capture(b"ab")
            b, c = session.apply((a,), "multi-output", lambda data: (data[0], b"cd"))
            self.assertNotEqual(a, b)
            self.assertEqual(session.retained_bytes, 4)
            self.assertEqual(session.state_count, 3)
            before = (session.events, session.state_count, session.retained_bytes)
            for op in (lambda _: (b"ab", b"e"), lambda _: b"ab", lambda _: (bytearray(b"ab"),),
                       lambda _: session.capture(b"ab"), lambda _: (b"ab", b"ab", b"ab")):
                with self.assertRaises(ValueError):
                    session.apply((a,), "bad", op)
                self.assertEqual((session.events, session.state_count, session.retained_bytes), before)
            class MisleadingLength(list):
                def __len__(self): return 0
            with self.assertRaises(ValueError):
                session.apply((a,), "subclass", lambda _: MisleadingLength([b"ab"] * 4))
            with self.assertRaises(ValueError):
                session.apply(MisleadingLength([a]), "subclass", lambda _: self.fail("input subclass invoked"))
            self.assertEqual((session.events, session.state_count, session.retained_bytes), before)
            foreign = Session(max_bytes=2, max_states=1, max_events=1).capture(b"ab")
            self.assertNotEqual(a, foreign)
            self.assertEqual(len({a, foreign}), 2)
            with self.assertRaises(ValueError):
                session.read(foreign)
            with self.assertRaises(ValueError):
                session.read(StateRef(a.ordinal, a.sha256, a.nbytes, a.event))
            with self.assertRaises(ValueError):
                session.apply((a,), "", lambda data: data)
            self.assertEqual(session.apply((a,), "no artifacts", lambda _: ()), ())
            self.assertEqual(session.events[-1].outputs, ())
            self.assertEqual(session.state_count, 3)
            self.assertEqual(session.read(c), b"cd")
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                Session(max_bytes=bad, max_states=1, max_events=1)
        no_events = Session(max_bytes=10, max_states=1, max_events=0)
        with self.assertRaises(ValueError):
            no_events.apply((), "never invoked", lambda _: self.fail("event budget should refuse before call"))


    def test_interface_discovery_existing_primitives(self):
        from worker import repo_index as RI
        modules = {m["path"]: m for m in RI.build(REPO)}
        ss = modules["worker/state_session.py"]
        ap = modules["worker/admission_probe.py"]
        for m in (ss, ap):
            self.assertIn("worker/test_provenance.py", m["tested_by"])
            self.assertTrue(any(ref["path"] == "worker/test_provenance.py"
                                and ref["kind"] in ("qualified", "member")
                                for ref in m["test_imports"]))
        summary = RI.show([ss], max_parts=15)
        for method in ("Session.__init__(self, *, max_bytes, max_states, max_events)",
                       "Session.capture(self, payload, label)", "Session.apply(self, inputs, label, operation)",
                       "Session.read(self, ref)", "Session.copy(self, ref, label)"):
            self.assertIn(method, summary)
        bounded = RI.show([ss], max_parts=3)
        self.assertIn("class StateRef", bounded)
        self.assertIn("class Event", bounded)
        self.assertIn("class Session", bounded)
        self.assertNotIn("def Session.apply", bounded)
        self.assertIn("not coverage", summary)

    def test_interface_discovery_import_forms_and_optional_members(self):
        from pathlib import Path
        from worker import repo_index as RI
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = {
                "worker/session.py": '"""Snapshots."""\nclass S:\n    def materialise_alternative(self, *, source):\n        pass\n    def _private(self):\n        pass\nraise RuntimeError("not executed")\n',
                "router/session.py": '"""Decoy route."""\nclass Other:\n    pass\n',
                "worker/sub/session.py": '"""Nested decoy."""\n',
                "worker/test_qualified.py": "import router.session as other\n",
                "worker/test_member.py": "from worker import session as s\n",
                "worker/test_relative.py": "from . import session\n",
                "worker/test_bare.py": "import session\n",
                "worker/sub/test_up.py": "from .. import session\n",
                "worker/sub/test_invalid.py": "from ... import session\n",
                "worker/pkg.py": "class P: pass\n",
                "worker/pkg/__init__.py": "class Q: pass\n",
                "worker/test_ambiguous.py": "from worker import pkg\n",
                "worker/router.py": "",
                "router/__init__.py": "",
                "worker/test_top_package.py": "import router\n",
                "worker/pkg/submodule.py": "",
                "worker/test_local_dotted.py": "from pkg import submodule\nimport pkg.submodule\nfrom pkg.submodule import obj\n",

            }
            for path, source in files.items():
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(source)
            mods = RI.build(d)
            by = {m["path"]: m for m in mods}
            self.assertEqual(set(by["worker/session.py"]["tested_by"]),
                             {"worker/test_bare.py", "worker/test_member.py",
                              "worker/test_relative.py", "worker/sub/test_up.py"})
            self.assertEqual(by["router/session.py"]["tested_by"], ["worker/test_qualified.py"])
            self.assertEqual(by["worker/sub/session.py"]["tested_by"], [])
            for path in ("worker/pkg.py", "worker/pkg/__init__.py"):
                self.assertIn({"path": "worker/test_ambiguous.py", "reference": "worker.pkg",
                               "kind": "member-ambiguous"}, by[path]["test_imports"])
            self.assertIn({"path": "worker/test_top_package.py", "reference": "router",
                           "kind": "bare-ambiguous"}, by["worker/router.py"]["test_imports"])
            self.assertIn({"path": "worker/test_top_package.py", "reference": "router",
                           "kind": "absolute-bare-ambiguous"}, by["router/__init__.py"]["test_imports"])
            self.assertEqual({ref["kind"] for ref in by["worker/pkg/submodule.py"]["test_imports"]},
                             {"local-member", "local-qualified"})
            detail = RI.show([by["worker/session.py"]], max_parts=2)
            self.assertIn("S.materialise_alternative(self, *, source)", detail)
            self.assertNotIn("S._private", detail)
            for fn in (RI.rank, RI.rank_bm25):
                self.assertNotIn("worker/session.py", [m["path"] for m in fn(mods, "materialise alternative", 1)])
                self.assertEqual(fn(mods, "materialise alternative", 1, include_members=True)[0]["path"],
                                 "worker/session.py")
                self.assertEqual(fn(mods, "router/session.py", 1, include_members=True)[0]["path"], "router/session.py")


if __name__ == "__main__":
    unittest.main()
