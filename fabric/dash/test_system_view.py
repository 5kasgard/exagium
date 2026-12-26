"""Controls for the read-through viewer (stdlib only)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import system_view as V


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args],
                                   stderr=subprocess.STDOUT, text=True).strip()


class ViewTests(unittest.TestCase):
    def test_typed_edges_and_honest_missing(self):
        q = {"items": [
            {"id": "A", "title": "a", "status": "open", "blocked_by": ["B", "missing"],
             "parent": "B", "split_from": "B", "generated_from": "B", "informs": ["B"],
             "touches": ["worker/a.py (note)"],
             "runs": [{"at": "2026-12-25T12:00:00Z", "worker": "w", "outcome": "claim",
                       "from": "open", "to": "in progress"},
                      {"at": "2026-12-25T11:59:59Z", "actor": "x", "outcome": "legacy"}]},
            {"id": "B", "status": "done"}]}
        f = [{"id": "F", "status": "open", "claim": "fault", "file": "worker/a.py",
              "queue": ["A details", "absent"]}]
        out = V.project(V.G.Record(q, f))
        edges = {(e["source"], e["relation"], e["target"]) for e in out["edges"]}
        for rel in ("blocked_by", "parent", "split_from", "generated_from", "informs"):
            self.assertIn(("item:A", rel, "item:B"), edges)
        self.assertIn(("item:A", "touches", "file:worker/a.py"), edges)
        self.assertIn(("finding:F", "located_in", "file:worker/a.py"), edges)
        self.assertIn(("finding:F", "carried_by", "item:A"), edges)
        nodes = {n["id"]: n for n in out["nodes"]}
        self.assertTrue(nodes["item:B"]["present"])
        self.assertFalse(nodes["item:missing"]["present"])
        self.assertFalse(nodes["item:absent"]["present"])
        self.assertIsNone(nodes["file:worker/a.py"]["present"])
        self.assertEqual(out["status_counts"], {"open": 1, "done": 1})
        self.assertEqual([e["ordinal"] for e in out["events"]], [0, 1])
        self.assertEqual(out["events"][1]["actor"], "x")
        self.assertIsNone(out["events"][1]["from"])

    def test_refresh_observes_new_commit_not_cached_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            origin, local = Path(temp, "origin"), Path(temp, "local")
            origin.mkdir()
            git(origin, "init", "-b", V.BRANCH)
            git(origin, "config", "user.name", "fixture")
            git(origin, "config", "user.email", "fixture@example.test")
            def commit(status, register=True):
                q = origin / V.G.QUEUE
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_text(json.dumps({"items": [{"id": "A", "status": status}]}))
                f = origin / V.G.REGISTER
                f.parent.mkdir(parents=True, exist_ok=True)
                if register:
                    f.write_text(json.dumps({"id": "F", "queue": ["A"]})+"\n")
                else:
                    f.unlink()
                git(origin, "add", ".")
                git(origin, "commit", "-m", status)
                return git(origin, "rev-parse", "HEAD")
            first = commit("open")
            subprocess.check_call(["git", "clone", str(origin), str(local)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            a = V.read(local)
            self.assertEqual(a["source"]["commit"], first)
            self.assertEqual(a["status_counts"], {"open": 1})
            second = commit("done", register=False)
            self.assertEqual(V.read(local, local=True)["source"]["commit"], first)
            b = V.read(local)
            self.assertEqual(b["source"]["commit"], second)
            self.assertEqual(b["status_counts"], {"done": 1})
            self.assertIsNone(b["source"]["findings"])
            self.assertIn("not checked upstream", V.read(local, local=True)["source"]["mode"])
            git(local, "remote", "set-url", "origin", str(Path(temp, "missing")))
            with self.assertRaises(subprocess.CalledProcessError):
                V.read(local)
            self.assertEqual(git(local, "status", "--porcelain"), "")


if __name__ == "__main__":
    unittest.main()
