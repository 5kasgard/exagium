"""Known answers for the direct-context audit; no network or model calls."""
import pathlib
import subprocess
import tempfile
import unittest

import context_reach as C


class ContextReach(unittest.TestCase):
    def test_source_shape(self):
        src = "def run():\n    reply = ask(PROMPT.format(next=parent.get('next', '')[:12]))\n"
        self.assertEqual(C.prefix_limit(src, "run", "PROMPT"), 12)
        for bad in (src.replace("[:12]", "[:]"), src.replace("[:12]", "[12:]"),
                    src.replace("get('next'", "get('title'"), src.replace("PROMPT", "OTHER"), src + src):
            with self.assertRaises(ValueError):
                C.prefix_limit(bad, "run", "PROMPT")

    def test_cohort_boundary_and_dates(self):
        q = {"items": [{"id": "P1", "status": "open", "next": "x"*12+" 2026-12-22"},
                       {"id": "Q2", "status": "open", "next": "2026-12-22"+"x"*20},
                       {"id": "P3", "status": "parked", "next": "x"*50+" 2026-12-22"},
                       {"id": "K1", "status": "open", "next": "x"*50+" 2026-12-22"},
                       {"id": "P4", "status": "open", "next": "x"*12}]}
        r = C.audit(q, {"splitter": 12, "research_generator": 5})
        self.assertEqual(r["open_pq_goals"], 3)
        self.assertEqual(r["consumers"]["splitter"]["over_limit"], 2)
        self.assertEqual(r["consumers"]["splitter"]["with_dated_marker_beyond"], 1)
        self.assertEqual(r["consumers"]["splitter"]["items"][0]["date_markers_beyond"], [13])
        self.assertEqual(C.rule(r)["verdict"], "holds")
        self.assertEqual(C.rule(C.audit(q, {"splitter": 100}))["verdict"], "fails")
        self.assertEqual(C.rule(C.audit({"items": []}, {"splitter": 12}))["verdict"], "invalid")

    def test_reads_pinned_git_objects_not_worktree(self):
        with tempfile.TemporaryDirectory() as d:
            def git(*args):
                return subprocess.check_output(["git", "-C", d, *args], text=True).strip()
            def write(path, value):
                p = pathlib.Path(d, path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(value)
            git("init", "-q", "-b", "main")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "user.name", "fixture")
            write(C.QUEUE_PATH, '{"items":[{"id":"P1","status":"open","next":"xxxxxxxxxxxx 2026-12-22"}]}')
            for _, (path, function, template) in C.CONSUMERS.items():
                write(path, f"def {function}():\n    return {template}.format(next=parent.get('next', '')[:12])\n")
            git("add", ".")
            git("commit", "-qm", "fixture")
            sha = git("rev-parse", "HEAD")
            git("branch", "queue", sha)
            write(C.QUEUE_PATH, '{"items":[]}')
            r = C.run(d, "queue")
            self.assertEqual((r["code_sha"], r["queue_sha"]), (sha, sha))
            self.assertEqual(C.rule(r)["verdict"], "holds")
            with self.assertRaises(subprocess.CalledProcessError):
                C.run(d, "missing")
