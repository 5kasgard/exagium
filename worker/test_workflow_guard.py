"""workflow_guard policy: secret-bearing or control-plane paths are owner-only; a secret-free lane self-merges.
Includes a check over every real workflow in the repo, so the live set is safe now and a new secret lane can't slip in."""
import glob
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import workflow_guard as WG

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREE = "on: workflow_dispatch\npermissions: {contents: read}\njobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: python3 counter/count.py\n"
SECRET = FREE + "    env:\n      K: ${{ secrets.OPENROUTER_API_KEY }}\n"


class Policy(unittest.TestCase):
    def test_code_guards_are_owner(self):
        for p in ("AGENTS.md", "CLAUDE.md", "worker/tier.py", "worker/transitions.py", "worker/queue_ops.py",
                  "runner/jail.py", "counter/count.py", "tests/test_workflows.py", "audit/2026-11-17/render.py",
                  "worker/workflow_guard.py", "worker/test_workflow_guard.py",   # the policy guards itself (review)
                  "gate/reach.py", "gate/replay.py", "gate/test_reach.py"):      # the merge gate (plan v2 step 3)
            self.assertTrue(WG.needs_owner(p), p)

    def test_secret_free_workflow_self_merges(self):
        self.assertFalse(WG.needs_owner(".github/workflows/newlane.yml", FREE))
        self.assertTrue(WG.self_mergeable_workflow(".github/workflows/newlane.yml", FREE))

    def test_secret_workflow_is_owner(self):
        self.assertTrue(WG.needs_owner(".github/workflows/newlane.yml", SECRET))
        self.assertFalse(WG.self_mergeable_workflow(".github/workflows/newlane.yml", SECRET))

    def test_control_plane_workflow_is_owner_even_without_a_secret(self):
        for w in ("tests.yml", "worker.yml", "experiment.yml", "review.yml", "counter.yml", "loop.yml", "merge-gate.yml"):
            self.assertTrue(WG.needs_owner(f".github/workflows/{w}", FREE), w)

    def test_unreadable_or_bad_workflow_fails_closed(self):
        self.assertTrue(WG.needs_owner(".github/workflows/x.yml", None))        # could not read head: owner
        self.assertTrue(WG.needs_owner(".github/workflows/x.yml", "{ not: valid"))
        self.assertTrue(WG.needs_owner(".github/workflows/x.yml", "on: push\njobs: {}\n"))   # no jobs: owner

    def test_uses_action_or_write_perms_counts_as_secret(self):
        self.assertTrue(WG.exposes_secret("on: push\njobs:\n  a:\n    runs-on: x\n    steps:\n      - uses: ./.github/actions/act\n"))
        self.assertTrue(WG.exposes_secret("on: push\npermissions: write-all\njobs:\n  a:\n    runs-on: x\n    steps:\n      - run: true\n"))

    def test_non_github_code_is_not_owner(self):
        for p in ("experiments/foo.py", "router/engines.py", "kaggle/lane.py", "README.md", "research/cards/R1.md"):
            self.assertFalse(WG.needs_owner(p), p)

    def test_every_real_secret_workflow_is_owner_only(self):
        """Over the live repo: anything the test's privileged-job scan would flag must be owner under WG, and the
        self-mergeable set is exactly the secret-free, non-control-plane workflows."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("tw", os.path.join(ROOT, "tests", "test_workflows.py"))
        tw = importlib.util.module_from_spec(spec); spec.loader.exec_module(tw)
        priv = {os.path.basename(f) for f, _, _ in tw.MergeAllowlist()._privileged_jobs(ROOT)}
        selfmerge = []
        for f in sorted(glob.glob(os.path.join(ROOT, ".github", "workflows", "*.y*ml"))):
            rel = ".github/workflows/" + os.path.basename(f)
            text = open(f).read()
            if os.path.basename(f) in priv:
                self.assertTrue(WG.needs_owner(rel, text), f"{rel} exposes a secret but WG lets it self-merge")
            if WG.self_mergeable_workflow(rel, text):
                selfmerge.append(os.path.basename(f))
        self.assertTrue(all(w not in WG.CONTROL_WORKFLOWS for w in selfmerge))
        print(f"\nself-mergeable workflows ({len(selfmerge)}): {selfmerge}")


if __name__ == "__main__":
    unittest.main()
