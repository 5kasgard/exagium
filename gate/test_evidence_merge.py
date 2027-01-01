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
    changes = k.pop("changes", [CH("experiments/new_probe.py", "A", "000000"), CH("experiments/test_experiments.py")])
    run = {"id": 5, "path": ".github/workflows/tests.yml", "head_sha": H, "status": "completed", "conclusion": "success",
           "jobs": {"unit": "success", "workflow-audit": "success"}}
    run.update(k.pop("run", {}))
    return E.decide(REPO, pr, changes, k.pop("api_count", len(changes)), run, k.pop("checks", []),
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
                                 [CH("experiments/x.py")], 1, None, [], {"status": "ahead", "behind_by": 0},
                                 {"review": "PASS", "agent_check": "PASS"}, POLICY, RUN_BY)
        self.assertEqual(level, "refuse")   # no tests.yml run at all
        self.refused("failed or is still running", checks=[{"name": "x", "head_sha": H, "status": "completed", "conclusion": "failure"}])
        self.refused("failed or is still running", checks=[{"name": "x", "head_sha": H, "status": "queued", "conclusion": None}])
        self.assertEqual(world(checks=[{"name": "x", "head_sha": M, "status": "completed", "conclusion": "failure"}])[0], "merge")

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
                         {"contents": "write", "pull-requests": "write", "checks": "read", "actions": "read", "id-token": "write"})
        self.assertNotIn("secrets", text)


if __name__ == "__main__":
    unittest.main()
