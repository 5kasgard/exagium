"""Known-answer tests for worker/shift_brief.py, worker/closeout.py, and session_metrics.py."""
import importlib.util, io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import shift_brief as SB  # noqa: E402
import closeout as CO     # noqa: E402


def _load_session_metrics():
    p = os.path.join(REPO, "investigations", "inference-economics-2026-11", "session_metrics.py")
    spec = importlib.util.spec_from_file_location("_test_session_metrics", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestShiftBrief(unittest.TestCase):
    def _fixture_repo(self):
        td = tempfile.TemporaryDirectory()
        r = td.name
        os.makedirs(os.path.join(r, "audit", "periodic"))
        os.makedirs(os.path.join(r, "store"))
        os.makedirs(os.path.join(r, "tasks", "t1"))
        os.makedirs(os.path.join(r, "runner", "results", "x"))
        with open(os.path.join(r, "audit", "periodic", "connectors.json"), "w") as f:
            json.dump({"connectors": {"c1": {"evidence": ["store/seeds.json"]}, "c2": {"evidence": []}}}, f)
        with open(os.path.join(r, "store", "seeds.json"), "w") as f:
            json.dump({"problems": []}, f)
        with open(os.path.join(r, "tasks", "t1", "card.json"), "w") as f:
            json.dump({"kind": "k", "checker": "label", "baselines": ["majority"]}, f)
        res = {"task": "t1", "split": "dev", "run_id": "1", "candidates": {
            "a": {"mean": 0.75, "se": 0.1, "ir_per_item": 100, "items": [{"score": 1}, {"score": 1}, {"score": 1}, {"score": 0}]},
            "majority": {"mean": 0.5, "se": 0.1, "ir_per_item": 10, "items": [{"score": 1}, {"score": 0}, {"score": 0}, {"score": 1}]},
        }}
        with open(os.path.join(r, "runner", "results", "x", "dev-t1.json"), "w") as f:
            json.dump(res, f)
        # The isolated store loads its proposal judge from the fixture's code root.
        # Copy the real dependency as well; do not bypass the fail-closed loader.
        for rel in ("store/build.py", "store/query.py", "runner/proposals/judge.py"):
            dst = os.path.join(r, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(os.path.join(REPO, rel), encoding="utf-8") as sf, open(dst, "w", encoding="utf-8") as df:
                df.write(sf.read())
        return td

    def test_brief_under_2kb_core_prioritized_and_single_item(self):
        with self._fixture_repo() as r:
            q = {"items": [
                {"id": "K9", "status": "open", "value": "high", "touches": ["worker/x.py"], "title": "Ops tweak", "next": "do ops"},
                {"id": "B1", "status": "open", "value": "high", "touches": ["runner/b.py"], "title": "Blocked", "blocked_by": ["P34"], "next": "wait"},
                {"id": "P34", "status": "open", "value": "high", "touches": ["tasks/minif2f_lean/"], "title": "Lean 4 proofs", "next": "run loop\nmore", "runs": [{"at": "2026-12-07T00:00:00Z", "outcome": "claim"}]},
                {"id": "P19", "status": "open", "value": "high", "touches": ["distill/"], "title": "Distillation C infer", "next": "distill"},
            ]}
            prs = [{"number": 99, "title": "Test PR", "headRefName": "feat/x"}]
            out = SB.render_brief(r, queue=q, prs=prs, max_bytes=2048)
            self.assertLessEqual(len(out.encode("utf-8")), 2048)
            self.assertIn("P34", out)
            self.assertIn("P19", out)
            self.assertNotIn("K9", out)
            self.assertLess(out.index("P34"), out.index("B1"))
            self.assertIn("t1: a 0.750", out)
            self.assertIn("#99: Test PR", out)

            one = SB.format_item(q, "P34", max_bytes=1600)
            self.assertLessEqual(len(one.encode("utf-8")), 1600)
            self.assertIn("run loop", one)
            self.assertNotIn("Ops tweak", one)

    def test_prs_unreadable_says_unavailable_not_none(self):
        # 2026-12-08: gh pr list failed (no GraphQL) and the brief said "none" with 6 PRs open
        from unittest import mock
        with mock.patch.object(SB, "_run_json", return_value=None):
            self.assertIsNone(SB.open_prs(REPO))
        out = SB.render_brief(REPO, queue={"items": []}, prs=None, max_bytes=2048)
        self.assertIn("unavailable", out)
        self.assertNotIn("- none", out.split("## Open PRs", 1)[1])

    def test_prs_rest_fallback_when_graphql_fails(self):
        from unittest import mock
        rest = [{"number": 7, "title": "t", "headRefName": "b"}]
        with mock.patch.object(SB, "_run_json", side_effect=[None, rest]) as m:
            self.assertEqual(SB.open_prs(REPO), rest)
        self.assertEqual(m.call_args_list[1].args[0][:2], ["gh", "api"])

    def test_live_repo_brief_stays_under_budget(self):
        out = SB.render_brief(REPO, queue={"items": []}, prs=[], max_bytes=2048)
        self.assertLessEqual(len(out.encode("utf-8")), 2048)
        self.assertIn("adult:", out)


class TestCloseout(unittest.TestCase):
    def _delta(self, **over):
        d = {
            "id": "2026-12-07-test-delta",
            "started_at": "2026-12-07T10:00:00Z",
            "finished_at": "2026-12-07T10:05:00Z",
            "harness": "Antigravity",
            "session_ref": "sess-test",
            "context_segment": "initial",
            "via_account": "owner-github-oauth",
            "attribution_source": "owner-declared",
            "summary": "Verified Package 1 test delta.",
            "participants": [{"author": "author:orchestrator-neon", "role": "author", "targets": ["pr:999", "item:P11"]}],
            "commits": ["abc1234"],
            "files": ["worker/closeout.py"],
            "prs": [{"number": 999, "title": "Pkg 1", "merge_sha": "abc1234", "unit_run": "12345678901"}],
            "readme_row": {"date": "Dec 7", "summary": "Cut brief by 99.0% with script.", "evidence": "worker/shift_brief.py, run 12345678901"},
        }
        d.update(over)
        return d

    def test_validation_and_generation(self):
        log = CO.build_author_log(self._delta(), REPO)
        self.assertEqual(log["attribution_source"], "owner-declared")
        with self.assertRaises(ValueError):
            CO.build_author_log(self._delta(attribution_source="guessed"), REPO)
        with self.assertRaises(ValueError):
            CO.build_author_log(self._delta(participants=[{"author": "author:nope", "role": "author", "targets": ["pr:1"]}]), REPO)
        row = CO.format_readme_row(self._delta()["readme_row"], repo=REPO)
        self.assertIn("worker/shift_brief.py", row)
        with self.assertRaises(ValueError):
            CO.format_readme_row({"date": "Dec 7", "summary": "Cut cost by 99.0%", "evidence": "trust me"}, repo=REPO)
        ho = CO.render_handoff(self._delta())
        self.assertIn("# Handoff: 2026-12-07-test-delta", ho)
        self.assertIn("#999", ho)

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            dp = os.path.join(td, "delta.json")
            with open(dp, "w", encoding="utf-8") as fh:
                json.dump(self._delta(), fh)
            ho_p = os.path.join(td, "handoff.md")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = CO.main(["--in", dp, "--repo", REPO, "--handoff-out", ho_p, "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(ho_p))
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["dry_run"])


class TestSessionMetrics(unittest.TestCase):
    def test_analyse_real_repo(self):
        sm = _load_session_metrics()
        res = sm.analyse_repo(REPO)
        self.assertGreaterEqual(res["sessions_total"], 2)
        self.assertGreaterEqual(res["segments_total"], 5)
        self.assertGreater(res["total_prs_targeted"], 10)
        self.assertIn("owner-declared", res["by_attribution_source"])


class CloseoutAddNote(unittest.TestCase):
    """Shift notes go after the spec, so the spec's first 1500 chars (what the reviewer reads) do not move."""

    def test_note_goes_after_spec_and_once(self):
        spec = "Write x.py. Rule: holds if a > b."
        out = CO.add_note(spec, "[2026-12-16 Claude shift] reopened under #488.")
        self.assertTrue(out.startswith(spec))
        self.assertEqual(CO.add_note(out, "[2026-12-16 Claude shift] reopened under #488."), out)

    def test_empty_spec(self):
        self.assertEqual(CO.add_note("", "note"), "note")


if __name__ == "__main__":
    unittest.main()
