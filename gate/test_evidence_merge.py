"""The evidence gate decides from what git, GitHub and Forge Mail return: each condition is tested alone, including the
cases gpt named (a base advance, a revoked second review, a same-named check from another workflow, a protected file
renamed into an allowed directory), and the policy is checked against the live repository."""
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evidence_merge as E  # noqa: E402

REPO, H, M = "o/r", "a" * 40, "b" * 40
POLICY = E.load_policy()
RUN_BY = {"store/build.py", "experiments/run_one.py"}
CH = lambda p, st="M", old="100644", new="100644", op=None: {"status": st, "old_mode": old, "new_mode": new, "path": p, "old_path": op}


def world(**k):
    pr = {"number": 7, "state": "open", "draft": False, "merged": False,
          "head": {"sha": H, "repo": {"full_name": REPO}}, "base": {"ref": "main"}}
    pr.update(k.pop("pr", {}))
    changes = k.pop("changes", [CH("experiments/new_probe.py", "A", "000000"), CH("experiments/queue_drift.py")])
    run = {"id": 5, "path": ".github/workflows/tests.yml", "head_sha": H, "status": "completed", "conclusion": "success",
           "jobs": {"unit": "success", "workflow-audit": "success"}}
    run.update(k.pop("run", {}))
    return E.decide(REPO, pr, changes, k.pop("api_count", len(changes)), run, k.pop("checks", []), k.pop("statuses", {"total_count": 0}),
                    k.pop("compare", {"status": "ahead", "behind_by": 0}),
                    k.pop("verdicts", {"review": "PASS", "agent_check": "PASS"}), POLICY, RUN_BY)


class Decide(unittest.TestCase):
    def refused(self, fragment, **k):
        level, why, _ = world(**k)
        self.assertEqual(level, "refuse", why)
        self.assertTrue(any(fragment in w for w in why), why)

    def test_all_evidence_on_experiment_modules_merges(self):
        level, why, ev = world()
        self.assertEqual((level, why, ev["run"]), ("merge", [], 5))

    def test_wider_paths_are_only_reported(self):
        self.assertEqual(world(changes=[CH("store/pooled_parts.py")])[0], "report")
        self.assertEqual(world(changes=[CH("experiments/test_experiments.py")])[0], "merge")   # see change_reason
        self.assertEqual(world(changes=[CH("experiments/x.py"), CH("research/cards/R1.md")])[0], "report")

    def test_pull_request_shape(self):
        self.refused("open, ready", pr={"draft": True})
        self.refused("open, ready", pr={"state": "closed"})
        self.refused("same-repository", pr={"head": {"sha": H, "repo": {"full_name": "fork/r"}}})
        self.refused("same-repository", pr={"base": {"ref": "dev"}})
        self.refused("disagree", api_count=3)
        self.refused("disagree", changes=[], api_count=0)
        self.assertEqual(world(pr={"head": {"sha": "nope", "repo": {"full_name": REPO}}})[:2], ("refuse", ["no head sha"]))

    def test_changes(self):
        one = lambda *a, **kw: {"changes": [CH(*a, **kw)]}
        self.refused("renames", **one("experiments/x.py", "R", op="worker/tier.py"))   # a guarded file renamed into an allowed place
        self.refused("renames", **one("experiments/x.py", "C", op="worker/tier.py"))
        self.refused("renames", **one("experiments/x.py", "D"))
        self.refused("renames", **one("experiments/x.py", "T"))
        self.refused("mode", **one("experiments/x.py", "A", "000000", "120000"))         # a symlink
        self.refused("mode", **one("experiments/x.py", "A", "000000", "160000"))         # a submodule
        self.refused("mode", **one("experiments/x.py", "M", "100644", "100755"))         # made executable
        self.refused("code guard", **one("worker/tier.py"))
        self.refused("code guard", **one(".github/workflows/evidence-merge.yml", "A", "000000"))
        self.refused("code guard", **one(".github/merge-policy.json"))
        self.refused("code guard", **one("gate/evidence_merge.py"))
        self.refused("code guard", **one("AGENTS.md"))
        self.refused("refused for unattended", **one("audit/notes/x.md"))
        self.refused("refused for unattended", **one("experiments/token_probe.py"))
        self.refused("keyed or scoring", **one("store/build.py"))
        self.refused("keyed or scoring", **one("experiments/run_one.py"))
        self.refused("denied by", **one("fabric/mail/worker.js"))
        self.refused("denied by", **one("store/README.md"))
        self.refused("denied by", **one("research/.hidden.md"))
        self.refused("neither", **one("router/slots2.py"))
        self.refused("neither", **one("experiments/json.py"))   # would shadow the standard library (tier.merge_allowed)
        self.refused("neither", **one("experiments/sub/x.py"))
        self.refused("plain repository path", **one("experiments/../worker/tier.py"))
        self.refused("plain repository path", **one("/etc/passwd"))

    def test_tests_yml_at_the_head(self):
        self.refused("has not passed", run={"path": ".github/workflows/other.yml"})   # a same-named job from another workflow
        self.refused("has not passed", run={"head_sha": M})
        self.refused("has not passed", run={"status": "in_progress", "conclusion": None})
        self.refused("job unit", run={"jobs": {"workflow-audit": "success"}})
        self.refused("job workflow-audit", run={"jobs": {"unit": "success", "workflow-audit": "skipped"}})
        self.refused("has not passed", run={"conclusion": "failure"})
        level, why, _ = E.decide(REPO, {"state": "open", "head": {"sha": H, "repo": {"full_name": REPO}}, "base": {"ref": "main"}},
                                 [CH("experiments/x.py")], 1, None, [], {}, {"status": "ahead", "behind_by": 0},
                                 {"review": "PASS", "agent_check": "PASS"}, POLICY, RUN_BY)
        self.assertEqual(level, "refuse")   # no tests.yml run at all
        self.refused("failed or is still running", checks=[{"name": "x", "head_sha": H, "status": "completed", "conclusion": "failure"}])
        self.refused("failed or is still running", checks=[{"name": "x", "head_sha": H, "status": "queued", "conclusion": None}])
        self.assertEqual(world(checks=[{"name": "x", "head_sha": M, "status": "completed", "conclusion": "failure"}])[0], "merge")

    def test_commit_statuses(self):
        self.refused("commit statuses", statuses={"total_count": 1, "state": "failure"})
        self.refused("commit statuses", statuses={"total_count": 2, "state": "pending"})
        self.assertEqual(world(statuses={"total_count": 1, "state": "success"})[0], "merge")

    def test_only_this_prs_run_into_main_counts(self):
        # GitHub's run.pull_requests lists PRs open now with that head, not the PR that started the run; commits/{sha}/pulls
        # leaves out closed, unmerged PRs. So a run counts only from the PR's own branch, with no other PR ever from it.
        pr = {"number": 7, "head": {"sha": H, "ref": "b"}}
        run = lambda i, n=7, base="main", ev="pull_request", h=H, br="b", rep=REPO, t="2027-01-01T00:00:0%dZ": {
            "id": i, "created_at": t % i, "head_sha": h, "path": ".github/workflows/tests.yml", "event": ev,
            "head_branch": br, "head_repository": {"full_name": rep}, "pull_requests": [{"number": n, "base": {"ref": base}}]}
        T0 = "2027-01-01T00:00:00Z"
        pick = lambda runs, fb=(7,), wh=(7,), since=T0: E.pick_run(runs, pr, REPO, list(fb), list(wh), since)
        self.assertEqual(pick([run(1), run(2)])["id"], 2)
        self.assertIsNone(pick([run(1), run(2)], fb=(7, 8)))   # another PR, even closed, came from this branch
        self.assertIsNone(pick([run(1)], wh=(7, 8)))           # another open or merged PR shows this head
        self.assertIsNone(pick([run(1)], fb=()))
        self.assertIsNone(pick([run(1)], wh=()))
        self.assertEqual(pick([run(1), run(2, br="other")])["id"], 1)   # a run of another branch at the same commit
        self.assertEqual(pick([run(1), run(2, rep="fork/r")])["id"], 1)
        self.assertIsNone(pick([run(1), run(2)], since="2027-01-01T00:00:05Z"))   # the PR got its base after these runs
        self.assertEqual(pick([run(1), run(6)], since="2027-01-01T00:00:05Z")["id"], 6)
        self.assertIsNone(pick([run(1)], since=""))
        self.assertIsNone(pick([run(1, ev="push")]))
        self.assertIsNone(pick([run(1, h=M)]))
        self.assertIsNone(pick([dict(run(1), path=".github/workflows/x.yml")]))
        self.assertIsNone(pick([run(1, base="scratch")]))
        self.assertIsNone(E.pick_run([run(1)], {"number": 7, "head": {"sha": H}}, REPO, [7], [7], T0))   # no branch name

    def test_base_since(self):
        pr = {"created_at": "2027-01-01T00:00:00Z"}
        self.assertEqual(E.base_since(pr, [{"event": "commented", "created_at": "2027-01-02T00:00:00Z"}]), "2027-01-01T00:00:00Z")
        for ev in E.BASE_EVENTS:
            self.assertEqual(E.base_since(pr, [{"event": ev, "created_at": "2027-01-04T00:00:00Z"}]), "2027-01-04T00:00:00Z")
        self.assertEqual(E.base_since(pr, [{"event": "base_ref_changed", "created_at": "2027-01-02T00:00:00Z"},
                                           {"event": "base_ref_changed", "created_at": "2027-01-03T00:00:00Z"}]), "2027-01-03T00:00:00Z")

    def test_private_review_outcomes_are_not_printed(self):
        _, why, _ = world(verdicts={"review": "FIX-FIRST", "agent_check": "PASS"})
        self.assertEqual(E.public(why), ["review evidence incomplete"])

    def test_head_contains_main(self):
        self.refused("contain the current main", compare={"status": "diverged", "behind_by": 2})   # main advanced
        self.refused("contain the current main", compare={"status": "behind", "behind_by": 1})
        self.refused("contain the current main", compare={})
        self.assertEqual(world(compare={"status": "identical", "behind_by": 0})[0], "merge")

    def test_verdicts(self):
        self.refused("gpt's latest verdict on this head: none", verdicts={"agent_check": "PASS"})
        self.refused("agent check's latest verdict on this head: none", verdicts={"review": "PASS"})
        self.refused("FIX-FIRST", verdicts={"review": "FIX-FIRST", "agent_check": "PASS"})
        self.refused("FIX-FIRST", verdicts={"review": "PASS", "agent_check": "FIX-FIRST"})   # a revoked second review
        self.refused("none", verdicts={"error": 401})
        self.refused("none", verdicts=None)


class Loop(unittest.TestCase):
    """main(): which PRs are judged at all, one failure stops nothing else, one fast-forward per run, dry run merges nothing."""
    def run_main(self, prs, judged, dry="0"):
        import io
        import contextlib
        calls, seen = [], []
        saved = {k: getattr(E, k) for k in ("gh", "gh_all", "git", "closure", "judge", "load_policy")}

        def judge(repo, n, main_sha, run_by, policy):
            seen.append(n)
            r = judged[n]
            if isinstance(r, Exception):
                raise r
            return {"number": n}, r, [], {"head": f"{n:040d}", "run": 1, "files": ["experiments/x.py"]}
        E.gh = lambda path, method="GET", body=None: calls.append((method, path, body)) or {}
        E.gh_all, E.git = (lambda path, key=None: prs), (lambda *a: M + "\n")
        E.closure, E.judge, E.load_policy = (lambda *a, **k: {"x"}), judge, (lambda: POLICY)
        env = {"REPO": REPO, "DRY_RUN": dry}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                E.main()
        finally:
            for k, v in saved.items():
                setattr(E, k, v)
            for k, v in old.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        return seen, calls

    def pr(self, n, **k):
        p = {"number": n, "draft": False, "head": {"repo": {"full_name": REPO}}, "base": {"ref": "main"}}
        p.update(k)
        return p

    def test_forks_drafts_and_other_bases_are_not_even_fetched(self):
        prs = [self.pr(1, head={"repo": {"full_name": "fork/r"}}), self.pr(2, draft=True), self.pr(3, base={"ref": "x"}),
               self.pr(4, head={"repo": None}), self.pr(5)]
        seen, _ = self.run_main(prs, {5: "refuse"})
        self.assertEqual(seen, [5])

    def test_one_failure_stops_nothing_and_one_merge_per_run(self):
        seen, calls = self.run_main([self.pr(1), self.pr(2), self.pr(3), self.pr(4)],
                                    {1: RuntimeError("closure"), 2: "report", 3: "merge", 4: "merge"})
        self.assertEqual(seen, [1, 2, 3])   # after a merge the rest wait for the next run, against the new main
        patches = [c for c in calls if c[0] == "PATCH"]
        self.assertEqual(patches, [("PATCH", f"repos/{REPO}/git/refs/heads/main", {"sha": f"{3:040d}", "force": False})])
        self.assertEqual([c[1] for c in calls if c[0] == "POST"], [f"repos/{REPO}/issues/3/comments"])

    def test_dry_run_merges_nothing(self):
        _, calls = self.run_main([self.pr(3)], {3: "merge"}, dry="1")
        self.assertEqual([c for c in calls if c[0] != "GET"], [])


class Fallback(Decide):
    """A fallback verdict fills only a silent role, never outranks gpt or the agent check, and never stands alone."""
    def test_a_fallback_fills_only_a_silent_role(self):
        fr = {"fallback_review": "PASS"}
        self.assertEqual(world(verdicts=dict(fr, agent_check="PASS"))[0], "merge")
        self.assertEqual(world(verdicts=dict(fr, agent_check="PASS"))[2]["fallback"], "review")
        self.assertEqual(world(verdicts={"review": "PASS", "fallback_agent_check": "PASS"})[2]["fallback"], "agent_check")
        self.assertEqual(world(verdicts={"review": "PASS", "agent_check": "PASS"})[2]["fallback"], None)

    def test_a_real_verdict_always_outranks_the_fallback(self):
        self.refused("FIX-FIRST", verdicts={"review": "FIX-FIRST", "fallback_review": "PASS", "agent_check": "PASS"})
        self.refused("FIX-FIRST", verdicts={"review": "PASS", "agent_check": "FIX-FIRST", "fallback_agent_check": "PASS"})
        self.refused("FIX-FIRST", verdicts={"fallback_review": "FIX-FIRST", "agent_check": "PASS"})
        self.assertEqual(world(verdicts={"review": "PASS", "fallback_review": "FIX-FIRST", "agent_check": "PASS"})[0], "merge")

    def test_an_unparsed_answer_is_an_answer(self):
        # gpt replied in the fallback thread without an exact verdict line (a refusal, a prose objection): not silence
        self.refused("UNPARSED", verdicts={"review": "UNPARSED", "fallback_review": "PASS", "agent_check": "PASS"})
        self.assertEqual(world(verdicts={"review": "UNPARSED", "fallback_review": "PASS", "agent_check": "PASS"})[2]["fallback"], None)

    def test_a_fallback_never_stands_alone(self):
        self.refused("none", verdicts={"fallback_review": "PASS", "fallback_agent_check": "PASS"})
        self.refused("none", verdicts={"fallback_review": "PASS"})

    def test_overturned_merges_are_found(self):
        marks = [("review", H), ("agent_check", M)]
        table = {H: {"review": "FIX-FIRST"}, M: {"agent_check": "PASS"}}
        self.assertEqual(E.overturned(marks, table.get), [("review", H)])
        self.assertEqual(E.overturned([("review", H)], lambda h: {"review": "PASS"}), [])
        self.assertEqual(E.overturned([("agent_check", M)], lambda h: {"agent_check": "FIX-FIRST"}), [("agent_check", M)])
        body = f"<!-- evidence-gate fallback=review head={H} -->\nMerged by"
        self.assertEqual([m.groups() for m in E.MARK.finditer(body)], [("review", H)])

    def test_only_the_gates_own_comments_count(self):
        bot, anyone = {"login": "github-actions[bot]"}, {"login": "someone"}
        mark = f"<!-- evidence-gate fallback=review head={H} -->"
        self.assertEqual(E.marks_of([{"user": bot, "body": mark}], H), ([("review", H)], False))
        self.assertEqual(E.marks_of([{"user": anyone, "body": mark}], H), ([], False))            # nobody else can invent one
        self.assertEqual(E.marks_of([{"user": bot, "body": mark}], M), ([], False))                # only the merged head
        hide = {"user": anyone, "body": E.FLAGGED.format(H)}
        self.assertEqual(E.marks_of([{"user": bot, "body": mark}, hide], H), ([("review", H)], False))   # nor hide a real one
        self.assertEqual(E.marks_of([{"user": bot, "body": mark}, {"user": bot, "body": E.FLAGGED.format(H)}], H), ([("review", H)], True))
        self.assertEqual(E.marks_of([{"user": bot, "body": mark}, {"user": bot, "body": E.FLAGGED.format(M)}], H), ([("review", H)], False))


class FlagOverturns(unittest.TestCase):
    """flag_overturns: one issue then one comment per overturned merge; none when dry, already flagged, or the issue
    exists already (a failed comment never opens a second issue); only recent merges are read."""
    def go(self, comments, verdicts, issues=0, dry=False, merged="2099-01-01T00:00:00Z"):
        calls = []
        pr = {"number": 5, "merged_at": merged, "updated_at": merged, "head": {"sha": H}}
        def gh(path, method="GET", body=None):
            calls.append((method, path.split("?")[0]))
            if path.startswith("search/"):
                return {"total_count": issues}
            return [pr] if "pulls" in path else {}
        from unittest import mock
        with mock.patch.object(E, "gh", gh), mock.patch.object(E, "gh_all", lambda p: comments), \
                mock.patch.object(E, "verdicts_for", lambda r, n, h: verdicts):
            got = E.flag_overturns(REPO, dry)
        return got, [c for c in calls if c[0] == "POST"]

    def test_issue_before_comment_once(self):
        bot = {"login": "github-actions[bot]"}
        mark = {"user": bot, "body": f"<!-- evidence-gate fallback=review head={H} -->"}
        got, posts = self.go([mark], {"review": "FIX-FIRST"})
        self.assertEqual(got, [5])
        self.assertEqual(posts, [("POST", "repos/o/r/issues"), ("POST", "repos/o/r/issues/5/comments")])
        self.assertEqual(self.go([mark], {"review": "FIX-FIRST"}, issues=1)[1], [("POST", "repos/o/r/issues/5/comments")])
        self.assertEqual(self.go([mark], {"review": "FIX-FIRST"}, dry=True), ([5], []))
        self.assertEqual(self.go([mark, {"user": bot, "body": E.FLAGGED.format(H)}], {"review": "FIX-FIRST"}), ([], []))
        self.assertEqual(self.go([mark], {"review": "PASS"}), ([], []))
        self.assertEqual(self.go([mark], {"review": "UNPARSED"}), ([], []))          # only a FIX-FIRST overturns
        self.assertEqual(self.go([mark], {"review": "FIX-FIRST"}, merged="2000-01-01T00:00:00Z"), ([], []))


class TestsRunCalls(unittest.TestCase):
    """The URLs tests_run reads: the branch name is encoded, closed PRs from the branch are asked for, and base changes
    come from both the timeline and the events list."""
    def test_urls_and_event_sources(self):
        urls = []
        T = "2027-01-01T00:00:0%dZ"
        run = {"id": 9, "run_attempt": 2, "created_at": T % 5, "head_sha": H, "path": ".github/workflows/tests.yml",
               "event": "pull_request", "head_branch": "a&b#c", "head_repository": {"full_name": REPO}, "status": "completed",
               "conclusion": "success", "pull_requests": [{"number": 7, "base": {"ref": "main"}}]}
        def gh(path, method="GET", body=None):
            urls.append(path)
            return {"workflow_runs": [run]}
        def gh_all(path, key=None):
            urls.append(path)
            if "/pulls" in path:
                return [{"number": 7}]
            if path.endswith("/events"):      # the base changed after the run, seen only in the documented list
                return [{"event": "base_ref_changed", "created_at": T % 6}]
            if "/jobs" in path:
                return [{"name": "unit", "conclusion": "success"}]
            return []
        saved = E.gh, E.gh_all
        E.gh, E.gh_all = gh, gh_all
        try:
            pr = {"number": 7, "created_at": T % 1, "head": {"sha": H, "ref": "a&b#c"}}
            self.assertIsNone(E.tests_run(REPO, H, pr))
            self.assertIn(f"repos/{REPO}/pulls?state=all&head=o:a%26b%23c", urls)
            self.assertIn(f"repos/{REPO}/issues/7/events", urls)
            self.assertIn(f"repos/{REPO}/issues/7/timeline", urls)
            run["created_at"] = T % 7
            got = E.tests_run(REPO, H, pr)
            self.assertEqual((got["id"], got["jobs"]), (9, {"unit": "success"}))
            self.assertIn(f"repos/{REPO}/actions/runs/9/attempts/2/jobs", urls)
        finally:
            E.gh, E.gh_all = saved


class Diff(unittest.TestCase):
    def test_parse_raw_from_real_git(self):
        with tempfile.TemporaryDirectory() as d:
            g = lambda *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True, check=True).stdout
            g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
            os.makedirs(os.path.join(d, "worker")); os.makedirs(os.path.join(d, "experiments"))
            open(os.path.join(d, "worker", "tier.py"), "w").write("x = 1\n" * 20)
            open(os.path.join(d, "experiments", "a.py"), "w").write("a = 1\n")
            open(os.path.join(d, "experiments", "gone.py"), "w").write("g = 1\n")
            g("add", "-A"); g("commit", "-qm", "base")
            base = g("rev-parse", "HEAD").strip()
            g("mv", "worker/tier.py", "experiments/tier_copy.py")
            open(os.path.join(d, "experiments", "a.py"), "a").write("b = 2\n")
            g("rm", "-q", "experiments/gone.py")
            os.symlink("../worker", os.path.join(d, "experiments", "link.py"))
            g("add", "-A"); g("commit", "-qm", "head")
            got = E.parse_raw(g("diff", "--raw", "-M", "--no-abbrev", "-z", base, "HEAD"))
        by = {c["path"]: c for c in got}
        self.assertEqual(by["experiments/tier_copy.py"]["status"], "R")
        self.assertEqual(by["experiments/tier_copy.py"]["old_path"], "worker/tier.py")
        self.assertEqual((by["experiments/a.py"]["status"], by["experiments/a.py"]["new_mode"]), ("M", "100644"))
        self.assertEqual(by["experiments/gone.py"]["status"], "D")
        self.assertEqual(by["experiments/link.py"]["new_mode"], "120000")
        for c in got:
            if c["path"] != "experiments/a.py":
                self.assertIsNotNone(E.change_reason(c, POLICY, set())[1], c)


class LiveRepository(unittest.TestCase):
    """The policy against the real tree: nothing a keyed or scoring job runs can pass, and the gate guards itself."""
    @classmethod
    def setUpClass(cls):
        cls.run_by = E.closure(E.ROOT, POLICY["closure_skip"])
        cls.tracked = subprocess.run(["git", "-C", E.ROOT, "ls-files"], capture_output=True, text=True, check=True).stdout.split()

    def test_controls(self):
        for p in ("gate/evidence_merge.py", "worker/tier.py", "worker/workflow_guard.py", "store/build.py", "worker/split.py",
                  "router/probe.py", "experiments/run_one.py"):
            self.assertIn(p, self.run_by, p)   # the gate's own code and what it imports are run by a job holding a write token

    def test_nothing_run_by_a_keyed_or_scoring_job_is_covered(self):
        for p in sorted(self.run_by):
            self.assertIsNotNone(E.change_reason(CH(p), POLICY, self.run_by)[1], p)

    def test_merge_level_is_the_tiers_set_and_nothing_more(self):
        merge = [p for p in self.tracked if E.change_reason(CH(p), POLICY, self.run_by)[0] == "merge"]
        self.assertGreater(len(merge), 50)
        for p in merge:
            self.assertTrue(E.tier.merge_allowed(p), p)
            self.assertRegex(p, r"^experiments/[a-z][a-z0-9_]*\.py$")

    def test_workflow_shape(self):
        import yaml
        with open(os.path.join(E.ROOT, ".github", "workflows", "evidence-merge.yml")) as f:
            text = f.read()
        w = yaml.safe_load(text)
        on = w.get(True) or w.get("on")
        self.assertEqual(sorted(on), ["schedule", "workflow_dispatch"])   # never a pull_request trigger on a public repo
        self.assertEqual(w["permissions"], {"contents": "read"})
        self.assertEqual(w["jobs"]["gate"]["permissions"],
                         {"contents": "write", "pull-requests": "write", "checks": "read", "actions": "read", "issues": "write",
                          "id-token": "write"})
        self.assertNotIn("secrets", text)


if __name__ == "__main__":
    unittest.main()
