import json, os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(__file__))
import indicators as I

QP = "audit/2026-11-17/queue.json"


def commit(repo, items, t):
    p = os.path.join(repo, QP)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({"items": items}, open(p, "w"))
    env = dict(os.environ, GIT_AUTHOR_DATE=f"@{t} +0000", GIT_COMMITTER_DATE=f"@{t} +0000")
    subprocess.run(["git", "-C", repo, "add", "-A"], check=True)
    subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "q"], check=True, env=env)


class Flow(unittest.TestCase):
    def test_arrivals_closures_cycle_and_littles_law(self):
        d = tempfile.mkdtemp()
        subprocess.run(["git", "init", "-q", d], check=True)
        now = 1_800_000_000
        old = now - 30 * 86400
        commit(d, [{"id": "A", "status": "open"}], old)                                   # arrived before the window
        commit(d, [{"id": "A", "status": "open"}, {"id": "B", "status": "open", "origin": "new"}], now - 5 * 86400)
        commit(d, [{"id": "A", "status": "done"}, {"id": "B", "status": "open", "origin": "new"},
                   {"id": "C", "status": "open", "origin": "follow-up"}], now - 2 * 86400)
        q = {"items": [{"id": "A", "status": "done"}, {"id": "B", "status": "open", "origin": "new"},
                       {"id": "C", "status": "open", "origin": "follow-up"}]}
        f = I.flow(q, d, now=now)
        self.assertEqual(f["arrived"], 2)
        self.assertEqual(f["arrived_by_origin"], {"new": 1, "follow-up": 1})
        self.assertEqual(f["closed"], 1)
        self.assertEqual(f["median_hours_to_done"], 28 * 24.0)                            # A: first seen 30 days ago, done 2 days ago
        self.assertEqual(f["open_now"], 2)
        self.assertEqual(f["littles_wait_days"], round(2 / (1 / 7), 1))

    def test_no_closures_gives_no_wait_estimate(self):
        d = tempfile.mkdtemp()
        subprocess.run(["git", "init", "-q", d], check=True)
        commit(d, [{"id": "A", "status": "open"}], 1_800_000_000 - 86400)
        f = I.flow({"items": [{"id": "A", "status": "open"}]}, d, now=1_800_000_000)
        self.assertEqual((f["closed"], f["littles_wait_days"]), (0, None))


class Connectors(unittest.TestCase):
    def test_used_only_when_every_path_exists_and_is_not_empty(self):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "audit/periodic"))
        open(os.path.join(d, "real.json"), "w").write("{}")
        open(os.path.join(d, "empty.json"), "w").close()
        json.dump({"connectors": {"a": {"evidence": ["real.json"]}, "b": {"evidence": ["real.json", "missing.json"]},
                                  "c": {"evidence": ["empty.json"]}, "d": {"evidence": []}}},
                  open(os.path.join(d, "audit/periodic/connectors.json"), "w"))
        c = I.connectors(d)
        self.assertEqual(c["by_connector"], {"a": "used", "b": "not yet", "c": "not yet", "d": "not yet"})
        self.assertEqual((c["used"], c["total"]), (1, 4))



class Progress(unittest.TestCase):
    """Issue #264 F1: busy vs productive as a number."""
    NOW = 1_800_000_000

    def at(self, hours_ago):
        import datetime as dt
        return dt.datetime.fromtimestamp(self.NOW - hours_ago * 3600, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_classes_attempts_and_window(self):
        a = self.at
        items = [
            {"id": "R1", "status": "done", "touches": ["research/cards/R1.md"],
             "runs": [{"at": a(5), "outcome": "claim"}, {"at": a(4), "outcome": "merged", "to": "done"}]},
            {"id": "K1", "status": "done", "code": {"files": ["x.py"]}, "touches": ["x.py"],
             "runs": [{"at": a(30), "outcome": "claim"}, {"at": a(29), "outcome": "failed"}, {"at": a(28), "outcome": "redo"},
                      {"at": a(10), "outcome": "claim"}, {"at": a(9), "outcome": "merged", "to": "done"}]},
            {"id": "E1", "status": "done", "experiment": {"file": "experiments/e.py"}, "touches": ["experiments/e.py"],
             "runs": [{"at": a(2), "outcome": "solved", "to": "done"}]},
            {"id": "F1", "status": "done", "touches": ["facts/check.py"], "runs": [{"at": a(3), "outcome": "decide_done", "to": "done"}]},
            {"id": "D1", "status": "done", "touches": ["x.md"], "runs": [{"at": a(1), "outcome": "decide_done", "to": "done"}]},
            {"id": "OLD", "status": "done", "touches": ["x.py"], "code": {}, "runs": [{"at": a(24 * 9), "outcome": "merged", "to": "done"}]},
            {"id": "O1", "status": "open", "runs": [{"at": a(3), "outcome": "claim"}, {"at": a(2), "outcome": "guard_blocked"}]},
            {"id": "R2", "status": "open", "runs": [{"at": a(3), "outcome": "claim"}, {"at": a(2), "outcome": "no_claims"}]},
        ]
        r = I.progress({"items": items}, days=7, now=self.NOW)
        self.assertEqual(r["closed"], 5)                                     # OLD closed outside the window
        self.assertEqual(r["closed_by_class"], {"card": 1, "code": 2, "result": 1, "doc": 1})   # facts/ code is code
        self.assertEqual((r["worker_attempts"], r["failed_attempts"], r["research_nulls"]), (5, 2, 1))   # redo is no attempt
        self.assertEqual(r["result_share"], 0.2)
        self.assertEqual(r["attempts_per_closure"], 1.0)

    def test_no_queue_or_no_closures(self):
        self.assertIsNone(I.progress(None))
        r = I.progress({"items": [{"id": "O", "status": "open", "runs": []}]}, now=self.NOW)
        self.assertEqual((r["closed"], r["result_share"], r["attempts_per_closure"]), (0, None, None))

    def test_excludes_admin_drained_and_superseded_and_counts_null_results(self):
        a = self.at
        items = [
            {"id": "K228", "status": "done", "code": {}, "touches": ["x.py"],
             "runs": [{"at": a(2), "worker": "drain-script", "outcome": "decide_done", "to": "done", "result": "closed by rule: failed sub-item"}]},
            {"id": "K195", "status": "done", "code": {}, "touches": ["x.py"],
             "runs": [{"at": a(2), "worker": "claude-shift", "outcome": "solved", "to": "done", "result": "Superseded by PR #438"}]},
            {"id": "R10", "status": "done", "touches": ["research/cards/R10.md"],
             "runs": [{"at": a(2), "worker": "tier-claude", "outcome": "solved", "to": "done", "result": "null result: narrowed"}]},
            {"id": "E1", "status": "done", "experiment": {"file": "experiments/e.py"}, "touches": ["experiments/e.py"],
             "runs": [{"at": a(2), "worker": "claude-shift", "outcome": "solved", "to": "done", "result": "holds"}]},
        ]
        r = I.progress({"items": items}, days=7, now=self.NOW)
        self.assertEqual((r["closed"], r["admin_drained"], r["superseded"], r["null_results"], r["raw_done"]), (2, 1, 1, 1, 4))
        self.assertEqual(r["result_share"], 0.5)

class Autonomy(unittest.TestCase):
    """Owner 2026-12-09: a number for how often the system needs the owner and what it waits on now."""
    NOW = 1_800_000_000

    def at(self, hours_ago):
        import datetime as dt
        return dt.datetime.fromtimestamp(self.NOW - hours_ago * 3600, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_classes_walls_and_window(self):
        a = self.at
        items = [
            {"id": "W1", "status": "open", "runs": [{"at": a(2), "outcome": "guard_blocked"}]},
            {"id": "W2", "status": "escalated", "runs": [{"at": a(3), "outcome": "escalate", "reason": "owner-only: workflow file"}]},
            {"id": "C1", "status": "open", "runs": [{"at": a(4), "outcome": "failed", "reason": "KAGGLE secret not set"}]},
            {"id": "S1", "status": "open", "runs": [{"at": a(5), "outcome": "failed", "reason": "needs paid tier, no free model left"}]},
            {"id": "OLD", "status": "open", "runs": [{"at": a(24 * 9), "outcome": "guard_blocked"}]},        # outside window
            {"id": "P16", "status": "waiting on the owner", "runs": [{"at": a(50), "outcome": "hold"}]},
            {"id": "Q29", "status": "waiting on the owner", "runs": []},
            {"id": "OK", "status": "done", "runs": [{"at": a(1), "outcome": "solved", "to": "done"}]},
        ]
        r = I.autonomy({"items": items}, days=7, now=self.NOW)
        self.assertEqual(r["human_blocks"], 4)                                  # OLD is outside the window
        self.assertEqual(r["by_wall"], {"guard": 1, "owner": 1, "credential": 1, "spend": 1})
        self.assertEqual((r["owner_waiting"], r["owner_waiting_ids"]), (2, ["P16", "Q29"]))

    def test_no_queue(self):
        self.assertIsNone(I.autonomy(None))


if __name__ == "__main__":
    unittest.main()


class Mechanisms(unittest.TestCase):
    """2026-12-30: how often the Forge changes its own mechanisms, and does so by itself with a measurement."""
    NOW = 1_800_000_000

    def at(self, hours_ago):
        import datetime as dt
        return dt.datetime.fromtimestamp(self.NOW - hours_ago * 3600, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_changed_measured_own(self):
        a = self.at
        items = [
            # a splitter change the Forge made and merged itself (tier), with no measurement
            {"id": "K1", "status": "done", "origin": "generated", "split_from": "G1", "code": {"files": ["worker/split.py"]},
             "runs": [{"at": a(3), "worker": "tier-claude-haiku", "outcome": "confirm", "to": "done"}]},
            # the same goal's experiment: a verdict, so K1 counts as sibling-measured; it changes no mechanism itself
            {"id": "K2", "status": "done", "origin": "generated", "split_from": "G1", "experiment": {"name": "e"},
             "touches": ["router-runs:experiments/e"], "runs": [{"at": a(2), "worker": "experiment-run1", "outcome": "verdict", "to": "done"}]},
            # an experiment that edits the router and was merged by a Claude shift: changed and measured, not own
            {"id": "K3", "status": "done", "origin": "generated", "experiment": {"name": "f"}, "touches": ["router/route.py"],
             "runs": [{"at": a(2), "worker": "claude-shift-1", "outcome": "verdict", "to": "done"}]},
            # changed, measured and own: the number this exists for
            {"id": "K4", "status": "done", "origin": "generated", "experiment": {"name": "g"}, "touches": ["worker/tier.py"],
             "runs": [{"at": a(2), "worker": "experiment-run2", "outcome": "verdict", "to": "done"}]},
            # filed by an agent session: not own even though a Forge lane closed it
            {"id": "K5", "status": "done", "origin": "follow-up", "touches": [".github/workflows/x.yml"],
             "runs": [{"at": a(2), "worker": "pr-sync", "outcome": "merged", "to": "done"}]},
            # made by the worker, escalated as owner-only and merged outside; pr-sync only found the merge: not own
            {"id": "K10", "status": "done", "origin": "generated", "code": {"files": ["worker/digest.py"]},
             "runs": [{"at": a(4), "worker": "tier-claude-haiku", "outcome": "escalate", "result": "owner-only: keyed-merge"},
                      {"at": a(2), "worker": "pr-sync", "outcome": "solved", "to": "done"}]},
            # result rows under router/ are not a mechanism; 'solved' on merged code is not a measurement
            {"id": "K11", "status": "done", "origin": "generated", "touches": ["router/review/rows.jsonl"],
             "runs": [{"at": a(2), "worker": "tier-claude", "outcome": "solved", "to": "done"}]},
            # runs a mechanism, changes none
            {"id": "K6", "status": "done", "origin": "generated", "touches": ["tasks/optdigits/x.py"],
             "runs": [{"at": a(2), "worker": "tier-claude", "outcome": "confirm", "to": "done"}]},
            # left out: drained by rule, outside the window, not done
            {"id": "K7", "status": "done", "origin": "generated", "touches": ["worker/split.py"],
             "runs": [{"at": a(2), "worker": "drain-script", "outcome": "decide_done", "to": "done", "result": "closed by rule: x"}]},
            {"id": "K8", "status": "done", "origin": "generated", "touches": ["worker/split.py"],
             "runs": [{"at": a(24 * 9), "worker": "tier-claude", "outcome": "confirm", "to": "done"}]},
            {"id": "K9", "status": "open", "touches": ["worker/split.py"], "runs": []},
        ]
        r = I.mechanisms({"items": items}, days=7, now=self.NOW)
        self.assertEqual((r["closed"], r["changed"], r["measured"], r["own"], r["own_measured"], r["sibling_measured"]),
                         (8, 5, 2, 2, 1, 1))
        self.assertEqual((r["changed_share"], r["own_share_of_changed"]), (0.625, 0.4))

    def test_no_queue_or_no_change(self):
        self.assertIsNone(I.mechanisms(None))
        r = I.mechanisms({"items": [{"id": "O", "status": "open", "runs": []}]}, now=self.NOW)
        self.assertEqual((r["closed"], r["changed"], r["changed_share"], r["own_share_of_changed"]), (0, 0, None, None))


class Gravity(unittest.TestCase):
    """Q95: the gravity reading from a real git history, worker/indicators.py loaded by path."""
    def repo(self):
        d = tempfile.mkdtemp()
        subprocess.run(["git", "init", "-q", d], check=True)
        os.makedirs(os.path.join(d, "worker"))
        here = os.path.dirname(os.path.abspath(__file__))
        src = os.path.join(here, "..", "..", "worker", "indicators.py")
        open(os.path.join(d, "worker", "indicators.py"), "w").write(open(src).read())
        os.makedirs(os.path.join(d, "runner"))
        open(os.path.join(d, "runner", "r.py"), "w").write("a\nb\n")
        open(os.path.join(d, "notes.md"), "w").write("x\n")
        subprocess.run(["git", "-C", d, "add", "-A"], check=True)
        subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"], check=True)
        return d, sum(1 for _ in open(src))

    def test_reading_and_rule(self):
        d, w = self.repo()
        g = I.gravity(d, {"closed_by_class": {"result": 0, "code": 3}})
        self.assertEqual(g["ops"], {"added": w, "removed": 0, "net": w})
        self.assertEqual(g["core"], {"added": 2, "removed": 0, "net": 2})
        self.assertTrue(g["ops_outgrows_core"])
        self.assertEqual(g["closed"], 3)
        self.assertEqual(g["result_share"], 0.0)
        self.assertTrue(g["fires"])
        self.assertTrue(g["drift_fires"])
        # 1 result out of 12 closures keeps fires=False (legacy) while closing the loophole via drift_fires=True
        masked = I.gravity(d, {"closed_by_class": {"result": 1, "code": 8, "card": 3}})
        self.assertFalse(masked["fires"])
        self.assertTrue(masked["drift_fires"])
        self.assertLess(masked["result_share"], I.MIN_RESULT_SHARE)
        healthy = I.gravity(d, {"closed_by_class": {"result": 1}})
        self.assertFalse(healthy["fires"])
        self.assertFalse(healthy["drift_fires"])
        self.assertIsNone(I.gravity(d, None)["fires"])
        self.assertIsNone(I.gravity(d, None)["drift_fires"])
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.assertEqual(I.connectors(repo_root)["used"], 11)

    def test_refuses_a_shallow_clone(self):
        d, _ = self.repo()
        s = tempfile.mkdtemp()
        subprocess.run(["git", "clone", "-q", "--depth", "1", "file://" + d, s], check=True)
        self.assertIn("error", I.gravity(s, {"closed_by_class": {"result": 0}}))
