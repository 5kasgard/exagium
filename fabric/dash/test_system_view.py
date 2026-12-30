"""Controls for the read-through viewer (stdlib only)."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import system_view as V
import system_stale as S


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args],
                                   stderr=subprocess.STDOUT, text=True).strip()


class ViewTests(unittest.TestCase):
    def test_typed_edges_and_honest_missing(self):
        q = {"items": [
            {"id": "A", "title": "a", "status": "open", "blocked_by": ["B", "missing"],
             "parent": "B", "split_from": "B", "generated_from": "B", "informs": ["B"],
             "touches": ["worker/a.py (note)", "router-runs:worker/a.py", "worker-runs:worker/a.py", "branch: transfer/test"],
             "runs": [{"at": "2026-12-25T12:00:00Z", "worker": "w", "outcome": "claim",
                       "from": "open", "to": "in progress"},
                      {"at": "2026-12-25T11:59:59Z", "actor": "x", "outcome": "legacy"}]},
            {"id": "B", "status": "done"}]}
        f = [{"id": "F", "status": "open", "claim": "fault", "file": "worker/a.py",
              "queue": ["A details", "absent"]}]
        record = V.G.Record(q, f)
        canonical = record.graph()
        out = V.project(record)
        self.assertEqual(out["edges"], canonical["edges"])
        self.assertEqual(len(out["nodes"]), len(canonical["nodes"]))
        for expected, actual in zip(canonical["nodes"], out["nodes"]):
            self.assertEqual({k: actual[k] for k in expected}, expected)
        edges = {(e["source"], e["relation"], e["target"]) for e in out["edges"]}
        for rel in ("blocked_by", "parent", "split_from", "generated_from", "informs"):
            self.assertIn(("item:A", rel, "item:B"), edges)
        self.assertIn(("item:A", "touches", "path:worker/a.py"), edges)
        self.assertIn(("finding:F", "located_in", "path:worker/a.py"), edges)
        self.assertIn(("finding:F", "carried_by", "item:A"), edges)
        nodes = {n["id"]: n for n in out["nodes"]}
        self.assertEqual(nodes["item:B"]["state"], "present")
        self.assertEqual(nodes["ref:missing"]["state"], "unresolved")
        self.assertEqual(nodes["ref:absent"]["state"], "unresolved")
        self.assertEqual(nodes["path:worker/a.py"]["state"], "unchecked")
        self.assertEqual(nodes["path:router-runs:worker/a.py"]["namespace"], "router-runs")
        self.assertEqual(nodes["path:worker-runs:worker/a.py"]["namespace"], "worker-runs")
        self.assertIn("ref:branch: transfer/test", nodes)
        self.assertEqual(sum(e.get("weak", False) for e in out["edges"]), 2)
        self.assertIn(("item:A", "touches", "path:router-runs:worker/a.py"), edges)
        self.assertIn(("item:A", "touches", "path:worker-runs:worker/a.py"), edges)
        self.assertIn(("item:A", "touches", "ref:branch: transfer/test"), edges)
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

    def test_pinned_view_names_every_source_and_keeps_last_good(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp, "r")
            repo.mkdir()
            git(repo, "init", "-b", "main")
            git(repo, "config", "user.name", "fixture")
            git(repo, "config", "user.email", "fixture@example.test")
            def put(path, text, msg):
                f = repo / path
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text)
                git(repo, "add", ".")
                git(repo, "commit", "-m", msg)
                return git(repo, "rev-parse", "HEAD")
            run = lambda w: {"at": "2099-01-01T00:00:00Z", "worker": w, "from": "open", "outcome": "claim", "to": "in progress"}
            queue = put(V.G.QUEUE, json.dumps({"items": [{"id": "A", "status": "in progress", "runs": [run("worker-77")]},
                                                         {"id": "B", "status": "open", "runs": [run("worker-88")]},
                                                         {"id": "C", "status": "open", "runs": [run("worker-88")]}]}), "queue")
            rows = [{"run": "worker-77", "usage": {"total_tokens": 5}},   # one item's run: associated
                    {"run": "worker-88", "usage": {}},                    # B and C share the run: shared, usage unknown
                    {"run": "worker-99"}]                                 # no event in that run: unmatched
            ledger = put(V.LEDGER, "\n".join(map(json.dumps, rows)) + "\nnot json\n[1]\n", "ledger")
            later = put(V.G.QUEUE, json.dumps({"items": []}), "later queue")   # pinning, not the newest commit
            out = Path(temp, "system.json")
            V.write_pinned(repo, queue, later, ledger, out)
            d = json.loads(out.read_text())
            src = d["source"]
            self.assertEqual((src["status"], src["commit"]), ("current", queue))
            self.assertEqual(src["pins"]["queue"]["commit"], queue)
            self.assertEqual(src["pins"]["code"]["commit"], later)
            self.assertEqual(src["pins"]["ledger"]["commit"], ledger)
            self.assertIn("missing", src["pins"]["findings"])         # no register at that commit: said, not filled in
            self.assertEqual(d["status_counts"], {"in progress": 1, "open": 2})
            m = d["checks"]["model_calls"]
            self.assertEqual((m["ledger_rows"], m["associated_rows"], m["shared_rows"], m["unmatched_rows"]), (3, 1, 1, 1))
            self.assertEqual((m["coverage"], m["usage_unknown_rows"]), (round(1 / 3, 3), 2))
            self.assertEqual(m["unmatched_by_reason"]["no_event_in_run"], 1)
            self.assertEqual(src["pins"]["ledger"]["malformed_lines"], 2)   # said, not silently dropped
            self.assertTrue(m["attribution"].startswith("partial"))
            self.assertIn("findings register", src["not_covered"])
            self.assertTrue(d["checks"]["conformance"] and d["checks"]["outward"])
            self.assertNotIn("model calls", src["not_covered"])
            no_ledger = V.pinned(repo, queue, later, None)
            self.assertIn("missing", no_ledger["source"]["pins"]["ledger"])
            self.assertIn("model calls", no_ledger["source"]["not_covered"])
            self.assertNotIn("model_calls", no_ledger["checks"])
            msg = V.write_pinned(repo, "0" * 40, later, ledger, out)   # a source that cannot be read
            kept = json.loads(out.read_text())
            self.assertIn("FAILED", msg)
            self.assertEqual(kept["source"]["status"], "last good, not current")
            self.assertEqual((kept["source"]["commit"], kept["source"]["read_at"]), (queue, src["read_at"]))
            self.assertTrue(kept["source"]["error"])
            fresh = Path(temp, "none.json")
            V.write_pinned(repo, "0" * 40, later, ledger, fresh)
            self.assertNotIn("nodes", json.loads(fresh.read_text()))   # nothing good to keep: an error, never a view
            self.assertIn("error", json.loads(fresh.read_text()))
            fresh.write_text("[1, 2]")   # valid JSON but no view: still an error file, not a crash
            V.write_pinned(repo, "0" * 40, later, ledger, fresh)
            self.assertIn("error", json.loads(fresh.read_text()))
            bad = put(V.G.REGISTER, "{not json\n", "bad register")
            self.assertIn("findings register at " + bad[:12] + ", line 1", V.write_pinned(repo, bad, later, ledger, out))
            # the workflow's fallback when the builder cannot run at all: never leave a view looking current
            good = Path(temp, "good.json")
            V.write_pinned(repo, queue, later, ledger, good)
            S.mark_stale(good, "builder did not run")
            self.assertEqual(json.loads(good.read_text())["source"]["status"], "last good, not current")
            unlabelled = json.loads(good.read_text())
            del unlabelled["source"]["status"]
            good.write_text(json.dumps(unlabelled))
            S.mark_stale(good, "builder did not run")   # no status reads as current on the page: marked too
            self.assertEqual(json.loads(good.read_text())["source"]["status"], "last good, not current")
            self.assertEqual(list(Path(temp).glob("*.tmp")), [])
            fresh.write_text('{"error": "x"}')
            S.mark_stale(fresh, "builder did not run")
            self.assertFalse(fresh.exists())

    def test_page_says_when_a_view_is_not_current(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        page = Path(V.__file__).with_suffix(".html").read_text()
        fn = re.search(r"function sourceNote\(s,now\)\{.*?return \{source,error\}\}", page, re.S).group(0)
        pin = {"commit": "a" * 40, "commit_at": "2026-12-30T00:00:00Z"}
        base = {"mode": "hourly snapshot, pinned commits", "commit": "a" * 40, "read_at": "2026-12-30T00:00:00Z",
                "pins": {"queue": pin, "ledger": {**pin, "malformed_lines": 2}, "findings": {"missing": "x"}}}
        cases = [({**base, "status": "current"}, 1), ({**base, "status": "current"}, 3), ({**base, "read_at": "?"}, 1),
                 ({**base, "status": "last good, not current", "failed_at": "t", "error": "e"}, 1)]
        script = fn + ";const T=Date.parse('2026-12-30T00:00:00Z');console.log(JSON.stringify(" + json.dumps(cases) + \
            ".map(([s,h])=>sourceNote(s,T+h*36e5))))"
        out = json.loads(subprocess.check_output([node, "-e", script], text=True))
        self.assertEqual(out[0]["error"], "")                                  # fresh and current
        self.assertIn("Not current: not refreshed since", out[1]["error"])    # the hourly job stopped
        self.assertIn("Not current", out[2]["error"])                         # an unreadable read time is not current
        self.assertIn("last good, not current", out[3]["error"])              # the build failed
        self.assertIn("2 unreadable lines left out", out[0]["source"])
        self.assertIn("findings missing: x", out[0]["source"])


if __name__ == "__main__":
    unittest.main()
