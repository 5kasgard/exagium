import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim as A  # noqa: E402
import backlog as B  # noqa: E402
import transitions as T  # noqa: E402


def item(i, status, **k):
    return dict({"id": i, "title": i, "status": status, "kind": "test", "needs": "free", "touches": ["x"],
                 "filed_at": "2026-11-20T00:00:00Z"}, **k)


class Lanes(unittest.TestCase):
    def test_every_state_has_a_lane(self):
        """No status may fall through to 'unknown': a new state must get a consumer before it can hold items."""
        for st in T.STATES:
            if st == "done":
                continue
            L = B.lanes({"items": [item("A", st, next="owner-only: repo-settings" if st == "waiting on the owner" else "x",
                                        runs=[{"at": "2026-11-24T00:00:00Z", "outcome": "park", "result": "superseded"}])]})
            self.assertNotEqual(L["A"]["lane"], "orphan", st)

    def test_orphans(self):
        q = {"items": [item("A", "waiting on the owner", next="unsure what to do"),
                       item("B", "parked", next=" "),
                       item("C", "open", blocked_by=["B"]),
                       item("D", "open", next="Owner, 2026-11-19: add to the queue only, no work yet.")]}
        L = B.lanes(q)
        self.assertEqual([L[k]["lane"] for k in "ABCD"], ["orphan", "orphan", "orphan", "owner-only"])
        text, _, orphans, _ = B.report(q)
        self.assertEqual(sorted(orphans), ["A", "B", "C"])
        self.assertTrue(text.splitlines()[3].lstrip().startswith("ORPHAN"))

    def test_open_without_a_job_is_claude_work_not_hidden(self):
        L = B.lanes({"items": [item("A", "open", kind="decision", split_tried="2026-11-24T00:00:00Z")]})
        self.assertEqual(L["A"]["lane"], "claude")

    def test_free_item_naming_files_without_a_spec_says_so(self):
        q = {"items": [item("A", "open", touches=["tasks/anomaly.py", "tasks/test_drift.py"]),
                       item("B", "open", touches=["tasks/"]),
                       item("C", "open", touches=["tasks/a.py"], needs="claude")]}
        L = B.lanes(q)
        self.assertEqual(L["A"]["why"], "no job spec, names only files: worker-sized with one?")
        self.assertNotIn("job spec", L["B"]["why"] + L["C"]["why"])
        self.assertTrue(B.report(q)[0].splitlines()[-1].endswith(": A"))

    def test_open_experiment_is_worker_work(self):
        L = B.lanes({"items": [item("A", "open", kind="test", experiment={"name": "queue_drift"}),
                               item("B", "open", kind="test", experiment={"name": "no_such_experiment"})]})
        self.assertEqual((L["A"]["lane"], L["A"]["why"]), ("worker", "experiment"))
        self.assertEqual(L["B"]["lane"], "claude")

    def test_stale_and_undated(self):
        import datetime as dt
        now = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)
        L = B.lanes({"items": [item("A", "open", kind="decision"), item("B", "open", kind="decision", filed_at=None)]}, now)
        self.assertTrue(L["A"]["stale"])            # 11 days in the claude lane, limit 7
        self.assertFalse(L["B"]["stale"])           # undated: counted apart in the report, not called fresh or stale
        self.assertIsNone(L["B"]["age_days"])


class Wake(unittest.TestCase):
    """Deferred items (owner 2026-12-03: parking must not become forgetting)."""
    import datetime as _dt
    NOW = _dt.datetime(2026, 12, 10, tzinfo=_dt.timezone.utc)
    PARK = [{"at": "2026-12-03T00:00:00Z", "outcome": "filed", "from": None, "to": "parked", "result": "deferred"}]

    def d(self, i, **k):
        return item(i, "parked", parked_reason="deferred-until: x", runs=self.PARK, **k)

    def test_unwatched_deferred_items_are_orphans(self):
        q = {"items": [self.d("A"), self.d("B", wake=[{"nope": 1}]), self.d("C", wake=[{"item": "ZZ", "status": ["done"]}]),
                       self.d("D", wake=[{"filed": "("}]), self.d("E", wake=[{"after": "soon"}]),
                       self.d("F", wake=[{"item": "G", "status": ["finished"]}]), item("G", "open")]}
        L = B.lanes(q, self.NOW)
        self.assertEqual([L[k]["lane"] for k in "ABCDEF"], ["orphan"] * 6)

    def test_plain_parked_items_are_unchanged(self):
        L = B.lanes({"items": [item("A", "parked", parked_reason="piece-superseded: by B",
                                    runs=[{"at": "2026-12-01T00:00:00Z", "outcome": "park", "result": "superseded"}])]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "parked")

    def test_item_status_wakes(self):
        w = [{"item": "G", "status": ["open", "done"]}]
        L = B.lanes({"items": [self.d("A", wake=w), item("G", "blocked", blocked_by=["H"]), item("H", "open")]}, self.NOW)
        self.assertEqual((L["A"]["lane"], L["A"]["stale"]), ("parked", False))
        L = B.lanes({"items": [self.d("A", wake=w), item("G", "done")]}, self.NOW)
        self.assertEqual((L["A"]["lane"], L["A"]["stale"]), ("wake", True))
        self.assertIn("G is done", L["A"]["why"])

    def test_filed_wakes_only_on_items_filed_after_parking(self):
        w = [{"filed": "approval gate"}]
        old = item("O", "open", title="An approval gate for agents", filed_at="2026-12-01T00:00:00Z")
        L = B.lanes({"items": [self.d("A", wake=w), old]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "parked")     # filed before A was parked: not news
        new = item("N", "open", title="Build an APPROVAL GATE in forge-agent", filed_at="2026-12-05T00:00:00Z")
        L = B.lanes({"items": [self.d("A", wake=w), old, new]}, self.NOW)
        self.assertEqual((L["A"]["lane"], L["A"]["why"]), ("wake", "N filed matching /approval gate/"))
        undated = item("U", "parked", parked_reason="deferred-until: x", filed_at=None, wake=w)
        self.assertEqual(B.lanes({"items": [undated, new]}, self.NOW)["U"]["lane"], "orphan")   # no park date: cannot judge

    def test_review_date_is_the_backstop(self):
        L = B.lanes({"items": [self.d("A", wake=[{"after": "2026-12-31"}])]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "parked")
        L = B.lanes({"items": [self.d("A", wake=[{"after": "2026-12-09"}])]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "wake")

    def test_report_flags_wake_and_main_exits_nonzero(self):
        import json, tempfile
        q = {"items": [self.d("A", wake=[{"after": "2026-12-09"}])]}
        text, L, orphans, stale = B.report(q, self.NOW)
        self.assertEqual(stale, ["A"])
        self.assertTrue(any(l.lstrip().startswith("WAKE") for l in text.splitlines()))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:   # main() uses the real clock: a past date
            json.dump({"items": [self.d("A", wake=[{"after": "2026-01-01"}])]}, f)
        try:
            self.assertEqual(B.main([f.name]), 1)
        finally:
            os.unlink(f.name)

    def test_zoneless_times_do_not_crash(self):
        """Review 47094427367 (nemotron): an 'after' or filed time with no zone raised TypeError against aware times."""
        q = {"items": [self.d("A", wake=[{"after": "2026-12-09T00:00:00"}]),
                       self.d("B", wake=[{"filed": "gate"}]),
                       item("N", "open", title="gate", filed_at="2026-12-05T00:00:00")]}
        L = B.lanes(q, self.NOW)
        self.assertEqual((L["A"]["lane"], L["B"]["lane"]), ("wake", "wake"))


class LongSpecs(unittest.TestCase):
    def test_spec_past_the_reviewer_window_is_named(self):
        L = {"A": {"lane": "worker", "why": "code"}, "B": {"lane": "worker", "why": "code"},
             "C": {"lane": "claude", "why": "x"}, "D": {"lane": "worker", "why": "experiment"}}
        q = {"items": [{"id": "A", "next": "x" * 1501}, {"id": "B", "next": "x" * 1400 + " PREVIOUS ATTEMPT REJECTED: " + "y" * 900},
                       {"id": "C", "next": "x" * 3000}, {"id": "D", "next": "x" * 3000}]}
        self.assertEqual(B.long_specs(q, L), ["A"])


class RunItems(unittest.TestCase):
    def test_run_items_say_what_they_touch(self):
        """K71 was born with touches []; render.py refused opening it and the splitter crashed on every run (2026-11-25)."""
        import generate as G
        self.assertEqual(G.run_touches("packet_pilot"), "router-runs:experiments/packet_pilot/")
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.py")).read()
        self.assertNotIn('"touches": []', src)


class AimScore(unittest.TestCase):
    """P42 step 1a: a per-kind score that refuses to guess when a kind cannot be scored, and rewards headroom
    while penalising card cost."""

    def base(self, **k):
        return dict({"headroom": 0.5, "evaluable": 0.5, "clean": 0.5, "record": 1, "card_cost": 1.0}, **k)

    def test_no_headroom_scores_none(self):
        self.assertIsNone(A.score(self.base(headroom=None)))
        self.assertIsNone(A.score(self.base(evaluable=None)))    # evaluable None is unscored too, not guessed

    def test_higher_headroom_scores_higher(self):
        self.assertGreater(A.score(self.base(headroom=0.9)), A.score(self.base(headroom=0.3)))

    def test_higher_card_cost_scores_lower(self):
        self.assertLess(A.score(self.base(card_cost=4)), A.score(self.base(card_cost=1)))


from test_context_econ import TestShiftBrief, TestCloseout, TestSessionMetrics, CloseoutAddNote  # noqa: E402, F401


if __name__ == "__main__":
    unittest.main()


class Drain(unittest.TestCase):
    """S1-F014 (2026-12-12): machine-parked items settled by rule, no model; anything a person or Claude parked, owner
    rulings, wake conditions and blockers of live items stay parked (independent review 2026-12-12)."""
    def q(self):
        def it(id, st, runs=(), **k):
            return dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        tier = lambda out, res: {"worker": "tier-claude-haiku-5-5", "outcome": out, "result": res}
        return {"items": [
            it("P1", "open"), it("P2", "done"),
            it("K1", "parked", [tier("resplit", "tier: failed after its retry, parked for a smaller split; last: too big")], split_from="P1"),
            it("K2", "parked", [tier("resplit", "parked for a smaller split")], split_from="P2"),
            it("K3", "parked", [{"worker": "generator", "outcome": "reject", "result": "decision model p=0.27"}], origin="generated"),
            it("Q1", "parked", [], next="Parked 2026-11-18 (owner: build order first)"),
            it("Q2", "parked", [tier("resplit", "x")], split_from="P1", parked_reason="owner-hold"),
            it("K4", "parked", [tier("resplit", "parked for a smaller split")], split_from="P1"),
            it("K5", "parked", [tier("park", "no live effect")]),
            it("K6", "parked", [tier("resplit", "x")], split_from="GONE"),
            it("K7", "open", [tier("resplit", "x")], split_from="P1"),
            it("K8", "parked", [{"worker": "claude-shift", "outcome": "resplit", "result": "Re-cut under Q75 if an arm64 runner exists"}], split_from="P1"),
            it("K9", "parked", [tier("resplit", "parked for a smaller split")], split_from="P1"),
            it("K10", "open", blocked_by=["K9"])]}

    def test_rules(self):
        import drain as D
        closes = dict(D.plan(self.q(), wake=lambda i: i["id"] == "K4"))
        self.assertEqual(set(closes), {"K1", "K2", "K3"})       # failed children (live and done parent), a gate reject
        self.assertIn("parent live", closes["K1"])
        self.assertIn("too big", closes["K1"])                   # the failure stays on the closed item's own record
        self.assertIn("parent done", closes["K2"])
        # owner wording, owner parked_reason, a wake condition, no rule, no parent, not parked, a Claude-shift ruling,
        # and K9, which the live K10 is blocked by
        for kept in ("Q1", "Q2", "K4", "K5", "K6", "K7", "K8", "K9"):
            self.assertNotIn(kept, closes)

    def test_orphan_sibling_closes_with_its_failed_blocker(self):
        """2026-12-17: drain kept a failed sub-item while its unstarted sibling waited on it, so the sibling could never
        start and each re-split of the parent cut a new pair (orphans 6 -> 15 in a day). Both now close together; a
        waiter that is started, from another split, or also blocked by a live item still keeps the blocker parked."""
        import drain as D
        tier = {"worker": "tier-claude-haiku-5-5", "outcome": "resplit", "result": "tier: failed after its retry, parked for a smaller split"}
        def it(id, st, runs=(), **k):
            return dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        q = {"items": [
            it("P1", "open"), it("L1", "in progress"),
            it("A", "parked", [tier], split_from="P1"), it("A2", "open", blocked_by=["A"], split_from="P1"),
            it("B", "parked", [tier], split_from="P1"), it("B2", "open", blocked_by=["B", "L1"], split_from="P1"),
            it("C", "parked", [tier], split_from="P1"), it("C2", "open", blocked_by=["C"], split_from="P9"),
            it("D", "parked", [tier], split_from="P1"), it("D2", "in progress", blocked_by=["D"], split_from="P1"),
            it("E", "parked", [tier], split_from="P1"), it("E2", "open", blocked_by=["E"], split_from="P1"),
            it("E3", "open", blocked_by=["E"], split_from="P1")]}
        closes = dict(D.plan(q))
        self.assertEqual(set(closes), {"A", "A2", "E", "E2", "E3"})
        self.assertIn("waited on A", closes["A2"])

    def test_orphan_chain_closes_with_its_failed_blocker(self):
        """2026-12-18: the pair rule kept the shape of P40's split (K264 failed; K266 waits on K264, K262 on K266,
        K263 on K262 and K264), because K263's blocker K262 was live, so four items sat orphaned for two days. The
        whole unstarted chain now closes with the failed item; a chain member blocked by a live item outside the
        chain, or a started member, keeps everything."""
        import drain as D
        tier = {"worker": "tier-claude-haiku-5-5", "outcome": "resplit", "result": "tier: failed after its retry, parked for a smaller split"}
        def it(id, st, runs=(), **k):
            return dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        def chain(pre, live=None, started=False):
            return [it(pre + "64", "parked", [tier], split_from="P40"),
                    it(pre + "66", "open", blocked_by=[pre + "64"], split_from="P40"),
                    it(pre + "62", "in progress" if started else "open", blocked_by=[pre + "66"] + ([live] if live else []), split_from="P40"),
                    it(pre + "63", "open", blocked_by=[pre + "62", pre + "64"], split_from="P40")]
        q = {"items": [it("P40", "open"), it("L1", "in progress")] + chain("K") + chain("M", live="L1") + chain("S", started=True)}
        closes = dict(D.plan(q))
        self.assertEqual(set(closes), {"K64", "K66", "K62", "K63"})
        self.assertIn("waited on K64", closes["K63"])
        self.assertTrue(closes["K64"].startswith("closed by rule: failed sub-item of P40"))

    def test_closes_go_through_the_table(self):
        import transitions as T
        self.assertEqual(T.next_status("parked", "decide_done"), "done")

    def test_runs_isolated_with_nothing_to_close(self):
        """Run as CI does (python3 -I, which implies -P): it must import its siblings and, with nothing to close, write nothing."""
        import json, subprocess, tempfile
        here = os.path.dirname(os.path.abspath(__file__))
        with tempfile.TemporaryDirectory() as wt:
            os.makedirs(os.path.join(wt, "audit/2026-11-17"))
            json.dump({"items": [{"id": "P1", "status": "open", "title": "x", "next": "x", "runs": []}]},
                      open(os.path.join(wt, "audit/2026-11-17/queue.json"), "w"))
            r = subprocess.run([sys.executable, "-I", os.path.join(here, "drain.py"), wt, "--apply"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            self.assertEqual(json.loads(r.stdout)["closes"], 0)
