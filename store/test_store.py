"""Known-answer tests for the store (queue P11). A fixture repo is built in a temp dir; no network."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import query  # noqa: E402
import seed  # noqa: E402


def write(root, path, obj):
    p = os.path.join(root, path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj))


def git(root, *a):
    subprocess.run(["git", "-C", root, *a], check=True, capture_output=True)


def result(task, split, run, parts):
    return {"task": task, "split": split, "run_id": run, "candidates": {
        p: {"mean": sum(s) / len(s), "se": 0.1, "ir_per_item": cost, "items": [{"score": x} for x in s]}
        for p, (s, cost) in parts.items()}}


class Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        r = cls.root = cls.tmp.name
        git(r, "init", "-q", "-b", "main")
        git(r, "config", "user.email", "t@t"); git(r, "config", "user.name", "t")
        write(r, "store/seeds.json", {"problems": [
            {"id": "hf:image-classification", "name": "Image Classification", "source": "u"},
            {"id": "hf:robotics", "name": "Robotics", "source": "u"}]})
        write(r, "tasks/optdigits/card.json", {"kind": "vision", "checker": "label", "baselines": ["majority"]})
        write(r, "tasks/sat/card.json", {"kind": "verifier", "checker": "check.py", "baselines": ["sat-zeros"]})
        write(r, "runner/candidates/majority/train.py", "")
        write(r, "runner/candidates/unrun/train.py", "")
        # a right on items 0,1; b right on 1,2; c right on 1 only -> oracle 3/4, a and b each solo on one item
        write(r, "runner/results/x/dev-optdigits.json", result("optdigits", "dev", "100", {
            "a": ([1, 1, 0, 0], 10), "b": ([0, 1, 1, 0], 5), "c": ([0, 1, 0, 0], 1)}))
        write(r, "runner/results/x/old-dev-optdigits.json", result("optdigits", "dev", "99", {"a": ([0, 0, 0, 0], 1)}))
        write(r, "runner/results/x/confirm-optdigits.json", result("optdigits-confirm", "dev", "101", {
            "a": ([1, 0], 10)}))
        write(r, "runner/results/x/reproduce.json", {"bytes_equal": True})
        write(r, "runner/results/y/confirm-optdigits.json", result("optdigits-confirm", "dev", "102", {
            "prop-9-0": ([1, 1], 3)}))
        e1, e2 = result("text", "dev", "", {"a": ([1], 1)}), result("text", "dev", "", {"a": ([0], 1)})
        write(r, "runner/results/e1/dev-text.json", e1); write(r, "runner/results/e2/dev-text.json", e2)
        write(r, "runner/results/z/dev-adult.json", result("adult", "dev", "7", {
            "a": ([1, 0, 1], 1), "b": ([1, 1], 1)}))
        git(r, "add", "-A"); git(r, "commit", "-qm", "main")
        git(r, "checkout", "-q", "--orphan", "proposals"); git(r, "rm", "-rqf", ".")
        write(r, "proposals/prop-1-0/result.json", {"task": "optdigits", "valid": True, "mean": 0.9, "se": 0.01})
        write(r, "proposals/prop-1-1/result.json", {"task": "optdigits", "valid": False})
        write(r, "proposals/prop-1-2/result.json", {"task": "optdigits", "extract": "not scored", "valid": False})
        write(r, "proposals/prop-1-3/result.json", {"task": "optdigits", "valid": True, "mean": 0.5, "se": 0.1})
        write(r, "proposals/prop-1-3/peritem.json", {"task": "optdigits", "split": "dev", "n": 2, "score_bits": "AQ=="})
        git(r, "add", "-A"); git(r, "commit", "-qm", "proposals"); git(r, "checkout", "-q", "main")
        cls.db = build.build(r, os.path.join(r, "forge.db"))

    @classmethod
    def tearDownClass(cls):
        cls.db.close(); cls.tmp.cleanup()

    def status(self, id):
        return self.db.execute("select status from node where id=?", (id,)).fetchone()[0]

    def test_status_is_derived(self):
        self.assertEqual(self.status("hf:robotics"), "seeded")
        self.assertEqual(self.status("hf:image-classification"), "stubbed")  # a Forge task is an instance of it
        self.assertEqual(self.status("part:unrun"), "stubbed")
        self.assertEqual(self.status("part:a"), "evaluated")
        self.assertEqual(self.status("part:prop-1-0"), "evaluated")
        self.assertEqual(self.status("part:prop-1-1"), "stubbed")
        self.assertEqual(self.status("part:prop-1-2"), "stubbed")

    def test_confirm_runs_are_a_split_of_the_base_task(self):
        row = self.db.execute("select task, split from measure where run='101'").fetchone()
        self.assertEqual(row, ("task:optdigits", "confirm:x"))
        # a second held-out set, cut with another seed, is a different split, never merged with the first
        row = self.db.execute("select split from measure where run='102'").fetchone()
        self.assertEqual(row, ("confirm:y",))

    def test_empty_run_id_falls_back_to_the_file(self):
        runs = {r for (r,) in self.db.execute("select run from measure where task='task:text'")}
        self.assertEqual(runs, {"runner/results/e1/dev-text.json", "runner/results/e2/dev-text.json"})

    def test_proposal_kind_from_its_name(self):
        kind = self.db.execute("select kind from node where id='part:prop-9-0'").fetchone()[0]
        self.assertEqual(kind, "proposal")

    def test_proposal_per_item_scores_when_kept(self):
        rows = self.db.execute("select idx, score from item where part='part:prop-1-3' order by idx").fetchall()
        self.assertEqual(rows, [(0, 1), (1, 0)])

    def test_ragged_run_left_out_of_wins(self):
        self.assertNotIn("task:adult dev", query.wins(self.db))

    def test_wins_known_answer(self):
        w = query.wins(self.db)["task:optdigits dev"]
        self.assertEqual(w["run"], "100")  # newest run with per-item scores, not run 99
        self.assertAlmostEqual(w["oracle"], 0.75)
        self.assertEqual(w["best_single"], "part:b")  # a and b both 0.5: the cheaper (5 < 10) leads
        only = {p["part"]: p["only_it_right"] for p in w["parts"]}
        self.assertEqual(only, {"part:a": 1, "part:b": 1, "part:c": 0})
        self.assertAlmostEqual(w["oracle_gap"], 0.25)

    def test_debt_is_counted_not_hidden(self):
        d = query.debt(self.db)
        self.assertEqual(d["no per-candidate results"], 1)
        self.assertEqual(d["proposal not valid"], 1)
        self.assertEqual(d["no per-item scores"], 1)
        self.assertEqual(d["proposal not scored"], 1)

    def test_coverage(self):
        c = query.coverage(self.db)
        self.assertEqual((c["problem_kinds"], c["with_forge_task"]), (2, 1))
        self.assertEqual(c["tasks_with_no_outside_kind"], ["task:sat"])

    def test_rebuild_from_scratch(self):
        out = os.path.join(self.root, "again.db")
        counts = []
        for _ in range(2):
            db = build.build(self.root, out)
            counts.append(db.execute("select count(*) from item").fetchone()[0]); db.close()
        self.assertEqual(counts[0], counts[1])


class Seeds(unittest.TestCase):
    def test_parse_both_sources_offline(self):
        raw = {seed.SOURCES["huggingface"]: json.dumps({"pipeline_tag": [{"id": "robotics", "label": "Robotics"}]}),
               seed.SOURCES["openml"]: json.dumps({"task_types": {"task_type": [{"id": "5", "name": "Clustering"}]}})}
        out = seed.build(get=lambda u: raw[u].encode(), today="2026-12-02")
        self.assertEqual([p["id"] for p in out["problems"]], ["hf:robotics", "openml:5"])
        self.assertEqual(len(out["sources"]["openml"]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
