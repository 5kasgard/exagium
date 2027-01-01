"""Known-answer tests for the store (queue P11). A fixture repo is built in a temp dir; no network."""
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sqlite3
import tempfile
import unittest
from contextlib import closing
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import query  # noqa: E402
import pooled_parts  # noqa: E402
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
        # what a failed proposal's record looks like, one of each kind on the branch (counts to 2026-12-21 in store/README.md)
        crash = "FAILED: prop-2-0 on adult: train.py exited 1:\nTraceback (most recent call last):\n  File \"/w/train.py\", line 3, in <module>\nIndexError: shape mismatch\n"
        for k, (rec, files) in enumerate([
                ({"extracted": True, "extract": "extracted", "failed_why": "FAILED: prop-2-0 on adult: train.py exited 1:"}, {"reproduce.txt": crash}),
                ({"extracted": True, "extract": "extracted", "failed_why": "FAILED: prop-2-1: infer exited 3"}, {"reproduce.txt": "FAILED: prop-2-1: infer exited 3\n"}),
                ({"extracted": True, "extract": "extracted", "mean": 0.7}, {}),
                ({"extracted": False, "extract": "not extracted: missing block(s): c"}, {"reply.md": "I would rather not.\n"}),
                ({"extracted": False, "extract": "not extracted: missing block(s): hypothesis, python, c"},
                 {"reply.md": "(no reply: status 400: {\"detail\": \"DEGRADED function cannot be invoked\"})"}),
                ({"extracted": False, "extract": "not scored"}, {"reply.md": "(no reply: status 0: TimeoutError)"}),
                ({"extracted": True, "extract": "extracted"}, {"reproduce.txt": "FAILED: prop-2-6 on adult: train.py exited 1:\nTraceback:\nzlib.error: bad\nValueError: x\n"}),
                ({"extracted": True, "extract": "extracted"}, {})]):
            write(r, f"proposals/prop-2-{k}/result.json", {"name": f"prop-2-{k}", "task": "adult", "valid": False, **rec})
            for f, t in files.items():
                write(r, f"proposals/prop-2-{k}/{f}", t)
        # review of #697 (2026-12-23): below the floor with per-item scores kept; damaged evidence; a record whose own reason
        # says the score job failed but whose reply.md shows the provider never answered; below the floor before K125
        write(r, "proposals/prop-2-2/peritem.json", {"task": "adult", "split": "dev", "n": 3, "score_bits": "BQ=="})   # 1,0,1
        write(r, "proposals/prop-3-0/result.json", '{"task": "adult", "valid": tr')
        write(r, "proposals/prop-3-1/result.json", "[]")
        write(r, "proposals/prop-3-4/result.json", {"task": "adult", "valid": "false"})   # fields of the wrong type
        write(r, "proposals/prop-3-5/result.json", {"task": "adult", "extracted": True, "extract": "extracted",
                                                    "reproduced": False, "valid": False})
        write(r, "proposals/prop-3-2/result.json", {"task": "adult", "extracted": False, "extract": "not scored",
                                                    "not_scored_why": "the scoring job failed", "valid": False})
        write(r, "proposals/prop-3-2/reply.md", "(no reply: status 503: Service Unavailable)")
        write(r, "proposals/prop-3-3/result.json", {"task": "adult", "extracted": True, "extract": "extracted",
                                                    "reproduced": True, "valid": False, "mean": 0.4, "se": 0.2})
        # review of ace311c (2026-12-23): a valid record without task and mean; damaged and inconsistent per-item scores;
        # per-item scores that name another task and split
        write(r, "proposals/prop-4-0/result.json", {"valid": True})
        ok = {"task": "adult", "extracted": True, "extract": "extracted", "reproduced": True, "valid": True, "mean": 0.8, "se": 0.01}
        write(r, "proposals/prop-4-1/result.json", ok)
        write(r, "proposals/prop-4-1/peritem.json", {"task": "adult", "split": "dev", "n": 20, "score_bits": "AQ=="})   # 1 byte for 20 items
        write(r, "proposals/prop-4-2/result.json", ok)
        write(r, "proposals/prop-4-2/peritem.json", {"task": "text", "split": "test", "n": 2, "score_bits": "AQ=="})
        write(r, "proposals/prop-4-3/result.json", dict(ok, valid=False, mean=0.3))
        write(r, "proposals/prop-4-3/peritem.json", '{"task": "adult", "n": 3, "sco')
        write(r, "proposals/prop-4-4/result.json", ok)
        write(r, "proposals/prop-4-4/peritem.json", {"task": "adult", "split": "dev", "n": 3, "scores": [1, 0]})
        write(r, "proposals/prop-4-5/result.json", dict(ok, mean=None))
        write(r, "proposals/prop-4-6/result.json", dict(ok, se=None))
        write(r, "proposals/prop-4-7/result.json", dict(ok, valid=False, ir_per_item={"x": 1}))
        write(r, "proposals/prop-4-8/result.json", ok)
        write(r, "proposals/prop-4-8/peritem.json", {"task": "text", "split": "dev", "n": 2, "score_bits": "AQ=="})   # task only
        write(r, "proposals/prop-4-9/result.json", ok)
        write(r, "proposals/prop-4-9/peritem.json", {"task": "adult", "split": "test", "n": 2, "score_bits": "AQ=="})   # split only
        write(r, "proposals/prop-5-0/result.json", ok)
        write(r, "proposals/prop-5-0/peritem.json", {"n": 2, "score_bits": "AQ=="})   # unlabelled
        git(r, "add", "-A"); git(r, "commit", "-qm", "proposals")
        cls.props = os.path.join(r, "_proposals_as_files")   # the branch as files, for judge.load_result
        shutil.copytree(os.path.join(r, "proposals"), cls.props)
        git(r, "checkout", "-q", "main")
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
        self.assertEqual(self.status("part:prop-1-2"), "stubbed")   # not scored: pending, never tested

    def test_tested_failures_are_not_stubs(self):
        # review of #697: a measured or failed proposal was "stubbed" (never scored), as if nobody had tried it
        self.assertEqual(self.status("part:prop-2-2"), "evaluated")   # ran, measured 0.7, below the floor
        self.assertEqual(self.status("part:prop-3-3"), "evaluated")
        for p in ("prop-1-1", "prop-2-0", "prop-2-1", "prop-2-3", "prop-2-6", "prop-2-7"):
            self.assertEqual(self.status("part:" + p), "failed", p)   # judged not valid without a score
        self.assertEqual(self.status("part:prop-3-0"), "stubbed")    # damaged evidence: nothing known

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
        # a proposal that failed is a result with a reason (outcome table), not a gap; until 2026-12-22 it was counted here, and
        # so was every call the provider had not answered
        self.assertEqual({k: d.get(k) for k in ("no per-candidate results", "proposal not valid", "no per-item scores", "proposal not scored")},
                         {"no per-candidate results": 1, "proposal not valid": None, "no per-item scores": 1, "proposal not scored": 1})
        self.assertEqual((d.get("unreadable result.json"), d.get("no per-item scores (below the floor)")), (7, 1))

    def test_damaged_evidence_is_not_a_failed_proposal(self):
        got = dict(((p, (res, why)) for p, res, why in self.db.execute(
            "select part, result, reason from outcome where part in ('part:prop-3-0', 'part:prop-3-1')")))
        self.assertEqual(got, {"part:prop-3-0": ("unreadable", "result.json is not valid JSON"),
                               "part:prop-3-1": ("unreadable", "result.json is not a JSON object with fields")})
        self.assertEqual(self.db.execute("select result, reason from outcome where part='part:prop-3-4'").fetchone(),
                         ("unreadable", "result.json lacks a true/false valid or extracted"))
        self.assertEqual(build.read_record(b'{"task": "adult"}')[0], None)
        self.assertEqual(self.db.execute("select result, reason from outcome where part='part:prop-3-5'").fetchone(),
                         ("not valid", "did not reproduce"))
        self.assertEqual(build.read_record(b"{}"), (None, "result.json is not a JSON object with fields"))
        self.assertEqual(build.read_record(b'{"valid": false}'), ({"valid": False}, None))

    def test_store_and_judge_read_every_record_alike(self):
        judge = build._load_judge()
        self.assertEqual(self.db.execute("select result, reason from outcome where part='part:prop-3-2'").fetchone(),
                         ("no reply", "no model reply: status 503: Service Unavailable)"))
        for path in sorted(glob.glob(os.path.join(self.props, "*", "result.json"))):
            name = os.path.basename(os.path.dirname(path))
            try:
                r = judge.load_result(path)
            except (ValueError, AttributeError):   # judge stops loudly on damaged evidence; the store records it as unreadable
                want = "unreadable"
            else:
                why = str(r.get("not_scored_why") or "")
                # the store calls a record unreadable where judge.board() would stop on it, or could not use it: valid not
                # true/false, a valid record without task, mean or se, a field of the wrong type (build.read_record)
                want = ("unreadable" if build.read_record(json.dumps(r))[0] is None
                        else "no reply" if why.startswith("no model reply")
                        else "not scored" if r.get("extract") == "not scored" else "valid" if r.get("valid") else "not valid")
            got = self.db.execute("select result from outcome where part=?", ("part:" + name,)).fetchone()[0]
            self.assertEqual(got, want, name)

    def test_ineligible_measurements_are_kept_apart(self):
        # review of #697: below-floor per-item scores were dropped; now kept, marked ineligible under today's objective
        rows = self.db.execute("select task, split, idx, score from ineligible_item where part='part:prop-2-2' order by idx").fetchall()
        self.assertEqual(rows, [("task:adult", "dev", 0, 1), ("task:adult", "dev", 1, 0), ("task:adult", "dev", 2, 1)])
        self.assertEqual(self.db.execute("select count(*) from item where part='part:prop-2-2'").fetchone(), (0,))
        self.assertEqual(self.db.execute("select eligible, objective from outcome where part='part:prop-2-2'").fetchone(),
                         (0, build.OBJECTIVE))
        self.assertEqual(self.db.execute("select eligible from outcome where part='part:prop-1-0'").fetchone(), (1,))
        self.assertEqual(self.db.execute("select eligible, objective from outcome where part='part:prop-1-2'").fetchone(), (None, None))
        self.assertNotIn("part:prop-2-2", {p["part"] for w in query.wins(self.db).values() for p in w["parts"]})

    def test_incomplete_or_mislabelled_evidence_is_debt_not_a_crash(self):
        # review of ace311c: these crashed the build, or stored another task's test scores as adult's dev scores
        why = dict(self.db.execute("select part, reason from outcome where result='unreadable' and part like 'part:prop-4-%'").fetchall())
        self.assertEqual(why, {"part:prop-4-0": "result.json says valid but lacks its task, mean or se",
                               "part:prop-4-5": "result.json says valid but lacks its task, mean or se",
                               "part:prop-4-6": "result.json says valid but lacks its task, mean or se",
                               "part:prop-4-7": "result.json has a ir_per_item that is not a finite number"})
        d = dict(self.db.execute("select path, reason from skipped where path like '%prop-4-%' or path like '%prop-5-0%'").fetchall())
        self.assertEqual({k.split(":", 1)[1]: v for k, v in d.items()}, {
            "proposals/prop-4-0/result.json": "unreadable result.json",
            "proposals/prop-4-5/result.json": "unreadable result.json",
            "proposals/prop-4-6/result.json": "unreadable result.json",
            "proposals/prop-4-7/result.json": "unreadable result.json",
            "proposals/prop-4-1/peritem.json": "damaged per-item scores",
            "proposals/prop-4-2/peritem.json": "per-item scores for another task or split",
            "proposals/prop-4-3/peritem.json": "damaged per-item scores",
            "proposals/prop-4-4/peritem.json": "damaged per-item scores",
            "proposals/prop-4-8/peritem.json": "per-item scores for another task or split",
            "proposals/prop-4-9/peritem.json": "per-item scores for another task or split",
            "proposals/prop-5-0/peritem.json": "per-item scores without their task or split"})
        for p in ("prop-4-1", "prop-4-2", "prop-4-3", "prop-4-4", "prop-4-8", "prop-4-9", "prop-5-0"):
            self.assertEqual(self.db.execute("select (select count(*) from item where part=?) + (select count(*) from"
                                             " ineligible_item where part=?)", ("part:" + p,) * 2).fetchone(), (0,), p)
        self.assertEqual(self.db.execute("select count(*) from measure where part in ('part:prop-4-1', 'part:prop-4-2')").fetchone(), (2,))
        self.assertEqual(build.read_record(b'{"valid": false, "mean": NaN}')[1], "result.json has a mean that is not a finite number")
        self.assertEqual(build.read_peritem({"task": "adult", "split": "dev", "n": 3, "score_bits": "BQ=="}, "adult"), ([1, 0, 1], None))
        self.assertEqual(build.read_peritem({"task": "adult", "split": "dev", "n": 2, "score_bits": "!!"}, "adult"), (None, "damaged per-item scores"))

    def test_failed_rebuild_keeps_the_previous_store(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "forge.db")
            build.build(self.root, out).close()
            count = lambda: closing(sqlite3.connect(out))
            with count() as db:
                before = db.execute("select count(*) from outcome").fetchone()
            with tempfile.TemporaryDirectory() as code, unittest.mock.patch.object(build, "CODE_ROOT", code):
                with self.assertRaises(RuntimeError):   # judge.py cannot be loaded: the build stops ...
                    build.build(self.root, out)
            with count() as db:
                self.assertEqual(db.execute("select count(*) from outcome").fetchone(), before)   # ... and the old store stays
            self.assertEqual(sorted(os.listdir(d)), ["forge.db"])   # no half-built file left behind

    def test_store_refuses_to_classify_without_judge(self):
        for body in (None, "raise ImportError('broken')\n", "x = 1\n"):   # missing, failing, lacking the shared rule
            with tempfile.TemporaryDirectory() as code, unittest.mock.patch.object(build, "CODE_ROOT", code):
                if body is not None:
                    write(code, "runner/proposals/judge.py", body)
                with self.assertRaises(RuntimeError):
                    build.build(self.root, os.path.join(code, "f.db"))

    def test_every_proposal_has_an_outcome_and_a_failed_one_its_reason(self):
        got = {p: (t, res, why) for p, t, res, why in self.db.execute("select part, task, result, reason from outcome")}
        self.assertEqual(len(got), 29)
        self.assertEqual({k: v[1:] for k, v in got.items() if k.startswith("part:prop-2")}, {
            "part:prop-2-0": ("not valid", "train.py crashed: IndexError"),
            "part:prop-2-1": ("not valid", "infer exited 3"),
            "part:prop-2-2": ("not valid", "ran, but not above the floor by 3 standard errors"),
            "part:prop-2-3": ("not valid", "not extracted: missing block(s): c"),
            "part:prop-2-4": ("no reply", "no model reply: status 400: {\"detail\": \"DEGRADED function cannot be invoked\"})"),
            "part:prop-2-5": ("no reply", "no model reply: status 0: TimeoutError)"),
            "part:prop-2-6": ("not valid", "train.py crashed: ValueError"),   # a record from before failed_why was kept: read from its log
            "part:prop-2-7": ("not valid", "no reason recorded")})
        self.assertEqual((got["part:prop-1-0"][1:], got["part:prop-1-2"][1:]), (("valid", None), ("not scored", "the scoring job failed")))
        self.assertEqual(self.db.execute("select part, mean from outcome where result = 'not valid' and mean is not null").fetchall(), [("part:prop-2-2", 0.7), ("part:prop-3-3", 0.4), ("part:prop-4-3", 0.3)])
        self.assertEqual(self.db.execute("select count(*) from measure where part = 'part:prop-2-2'").fetchone(), (0,))   # measured below the floor
        parts = {i for i, in self.db.execute("select id from node where id like 'part:prop-2-%'")}
        self.assertEqual(sorted(parts), [f"part:prop-2-{k}" for k in (0, 1, 2, 3, 6, 7)])   # nobody proposed anything in 4 and 5
        o = query.outcomes(self.db)["task:adult"]
        self.assertEqual(o["results"], {"valid": 6, "not valid": 9, "no reply": 3})   # prop-3-2, prop-3-3 since the review of #697
        self.assertEqual(o["not_valid_because"]["train.py crashed: IndexError"], 1)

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


class Pooled(unittest.TestCase):
    """pooled_parts.pooled (P44): all parts with per-item scores together, recovered ones marked, held-out check."""

    def db(self):
        db = sqlite3.connect(":memory:")
        db.executescript("create table item(run text, part text, task text, split text, idx int, score real);"
                         "create table recovery(part text);")
        rows = {"part:a": [1, 1, 1, 1, 0, 0, 0, 0], "part:prop-1-0": [0, 0, 0, 0, 1, 1, 0, 0],
                "part:prop-2-0": [0, 0, 0, 0, 0, 0, 1, 1], "part:short": [1, 1]}
        for part, xs in rows.items():
            run = part.split(":")[1] if "prop-" in part else "100"
            db.executemany("insert into item values (?,?,?,?,?,?)",
                           ((run, part, "task:t", "dev", i, x) for i, x in enumerate(xs)))
        db.execute("insert into item values ('200', 'part:prop-2-0', 'task:t', 'confirm', 0, 1)")
        db.execute("insert into item values ('200', 'part:a', 'task:t', 'confirm', 0, 0)")
        db.execute("insert into recovery values ('part:prop-2-0')")
        return db

    def test_pooled(self):
        p = pooled_parts.pooled(self.db(), k=3, seeds=4)["task:t dev"]
        self.assertEqual((p["parts"], p["recovered"], p["items"]), (3, 1, 8))   # the short part is left out
        self.assertEqual(p["best_single"], {"part": "part:a", "mean": 0.5})
        self.assertEqual((p["oracle"], p["oracle_without_recovered"]), (1.0, 0.75))
        self.assertEqual([(g["part"], g["recovered"]) for g in p["greedy"]],
                         [("part:a", False), ("part:prop-1-0", False), ("part:prop-2-0", True)])
        self.assertEqual(p["greedy"][-1]["covers"], 1.0)
        self.assertEqual(set(p["held_out_cover"]), {"best_single", "all", "without_recovered"})
        self.assertEqual(p["left_out"], 1)
        self.assertEqual(set(p["held_out_cost_of_dropping"]),
                         {"recovered", "other_proposals", "recovered_minus_other_proposals"})
        self.assertEqual(p["left_out_parts"], [{"part": "part:short", "missing": 6}])
        # the set starts with the best single part picked on the same half, so it covers at least as much
        self.assertGreaterEqual(p["held_out_cover"]["all"], p["held_out_cover"]["best_single"])

    def test_below_floor_parts_are_left_out(self):
        db = self.db()
        db.execute("create table ineligible_item(run text, part text, task text, split text, idx int, score real)")
        db.executemany("insert into ineligible_item values ('9', 'part:low', 'task:t', 'dev', ?, 1)", ((i,) for i in range(8)))
        p = pooled_parts.pooled(db, k=3, seeds=2)["task:t dev"]
        self.assertEqual((p["parts"], p["oracle"]), (3, 1.0))
        self.assertNotIn("part:low", [g["part"] for g in p["greedy"]])

    def test_two_disjoint_item_sets_are_unresolved(self):
        db = sqlite3.connect(":memory:")
        db.executescript("create table item(run text, part text, task text, split text, idx int, score real);"
                         "create table recovery(part text);")
        for part, ids in (("part:c", (2, 3)), ("part:a", (0, 1)), ("part:d", (2, 3)), ("part:b", (0, 1))):
            db.executemany("insert into item values ('1', ?, 'task:t', 'dev', ?, 1)", ((part, i) for i in ids))
        s = pooled_parts.pooled(db, k=2, seeds=1)["task:t dev"]
        self.assertEqual((s["left_out"], s["item_sets"]), (4, [{"items": 2, "parts": 2}, {"items": 2, "parts": 2}]))
        self.assertIn("unresolved", s)

    def test_a_few_parts_with_extra_items_do_not_decide_the_split(self):
        db = sqlite3.connect(":memory:")
        db.executescript("create table item(run text, part text, task text, split text, idx int, score real);"
                         "create table recovery(part text);")
        for j in range(6):
            db.executemany("insert into item values ('1', ?, 'task:t', 'dev', ?, ?)",
                           ((f"part:n{j}", i, int(i == j)) for i in range(8)))
        for j in range(2):   # two parts with one stray item id
            db.executemany("insert into item values ('1', ?, 'task:t', 'dev', ?, 1)", ((f"part:x{j}", i) for i in range(9)))
        s = pooled_parts.pooled(db, k=2, seeds=1)["task:t dev"]
        self.assertIn("unresolved", s)
        self.assertEqual(s["item_sets"], [{"items": 8, "parts": 6}, {"items": 9, "parts": 2}])

    def test_an_exact_tie_is_not_a_positive_half(self):
        """GPT #390: control cost averaged 0.3333333333333333, recovered cost 0.33333333333333337; the tie counted as
        a positive half. Costs are exact fractions now."""
        db = sqlite3.connect(":memory:")
        db.executescript("create table item(run text, part text, task text, split text, idx int, score real);"
                         "create table recovery(part text);")
        for part, xs in (("prop-1-0", [1, 1, 0, 1, 1, 0]), ("prop-2-0", [1, 0, 1, 0, 1, 1])):
            db.executemany("insert into item values (?,?,'task:t','dev',?,?)",
                           ((part, "part:" + part, i, x) for i, x in enumerate(xs)))
        db.execute("insert into recovery values ('part:prop-2-0')")
        d = pooled_parts.pooled(db, k=2, seeds=1, draws=3)["task:t dev"]["held_out_cost_of_dropping"]
        self.assertEqual(d["recovered"]["mean"], d["other_proposals"]["mean"])
        pair = d["recovered_minus_other_proposals"]
        self.assertEqual((pair["mean"], pair["above_zero"], pair["below_zero"]), (0.0, 0, 0))

    def test_left_out_names_are_capped_and_say_so(self):
        db = self.db()
        for j in range(25):
            db.executemany("insert into item values ('100', ?, 'task:t', 'dev', ?, 1)", ((f"part:s{j:02}", i) for i in range(2)))
        for j in range(30):   # enough full parts that the split resolves
            db.executemany("insert into item values ('100', ?, 'task:t', 'dev', ?, 0)", ((f"part:f{j:02}", i) for i in range(8)))
        p = pooled_parts.pooled(db, k=2, seeds=1)["task:t dev"]
        self.assertEqual((p["left_out"], p["left_out_parts_shown"], len(p["left_out_parts"])), (26, 20, 20))

    def test_spread_of_one_has_no_sd(self):
        p = pooled_parts.pooled(self.db(), k=3, seeds=1, draws=1)["task:t dev"]
        self.assertIsNone(p["held_out_cost_of_dropping"]["recovered"]["sd"])

    def test_recovered_only_where_the_rows_came_from_the_replay(self):
        c = pooled_parts.pooled(self.db(), k=3, seeds=2)["task:t confirm"]
        self.assertEqual(c["recovered"], 0)   # prop-2-0's confirm rows are from run 200, not the replay

    def test_one_item_split_has_no_held_out_figures(self):
        c = pooled_parts.pooled(self.db(), k=3, seeds=2)["task:t confirm"]   # GPT #386: held-out cover 0.0 from an empty half
        self.assertIn("insufficient", c["held_out_cover"])
        self.assertEqual(c["oracle"], 1.0)

    def test_short_copies_do_not_choose_the_items(self):
        """GPT #386: three copies of a 2-item part outnumbered the three 8-item parts and the query scored 2 items."""
        db = self.db()
        for name in ("part:short2", "part:short3"):
            db.executemany("insert into item values ('100', ?, 'task:t', 'dev', ?, ?)", ((name, i, 1) for i in range(2)))
        p = pooled_parts.pooled(db, k=3, seeds=2)["task:t dev"]
        self.assertEqual((p["items"], p["parts"], p["left_out"], p["recovered"]), (8, 3, 3, 1))
        self.assertEqual(p["best_single"], {"part": "part:a", "mean": 0.5})

    def test_no_full_set_is_unresolved(self):
        db = sqlite3.connect(":memory:")
        db.executescript("create table item(run text, part text, task text, split text, idx int, score real);"
                         "create table recovery(part text);")
        db.executemany("insert into item values ('1', ?, 'task:t', 'dev', ?, 1)", (("part:a", 0), ("part:b", 1)))
        self.assertIn("unresolved", pooled_parts.pooled(db, seeds=1)["task:t dev"])


class OnlyProposalResults(unittest.TestCase):
    """2026-12-30: revisit results under proposals/revisits/<proposal>/<attempt>/result.json were read as proposals named
    "revisits"; two of them broke the build (UNIQUE constraint on outcome.part). Only proposals/<name>/result.json is a
    proposal."""

    def test_deeper_results_are_not_proposals(self):
        with tempfile.TemporaryDirectory() as r:
            git(r, "init", "-q", "-b", "main")
            git(r, "config", "user.email", "t@t"); git(r, "config", "user.name", "t")
            write(r, "store/seeds.json", {"problems": []})
            git(r, "add", "-A"); git(r, "commit", "-qm", "main")
            git(r, "checkout", "-q", "--orphan", "proposals"); git(r, "rm", "-rqf", ".")
            res = {"task": "optdigits", "extracted": True, "extract": "extracted", "reproduced": True, "valid": True,
                   "mean": 0.5, "se": 0.1}
            write(r, "proposals/prop-1-0/result.json", res)
            write(r, "proposals/prop-1-0/peritem.json", {"task": "optdigits", "split": "dev", "n": 2, "score_bits": "AQ=="})
            for k in range(2):
                write(r, f"proposals/revisits/prop-1-{k}/known_fix-x/result.json", res)
            # a deeper per-item file sorts after the proposal's own and must not replace it
            write(r, "proposals/prop-1-0/sub/peritem.json", {"task": "optdigits", "split": "dev", "n": 2, "score_bits": "Ag=="})
            git(r, "add", "-A"); git(r, "commit", "-qm", "proposals")
            git(r, "checkout", "-q", "main")
            db = build.build(r, os.path.join(r, "forge.db"))
            self.assertEqual(db.execute("select part from outcome").fetchall(), [("part:prop-1-0",)])
            self.assertEqual(db.execute("select idx, score from item order by idx").fetchall(), [(0, 1), (1, 0)])
            db.close()


class Recovered(unittest.TestCase):
    """P44: per-item scores recovered by a replay (runner/proposals/recover.py) reach item only with a verified
    recovery.json that names these very bytes and agrees with the recorded mean; anything else is debt with a reason."""

    @classmethod
    def setUpClass(cls):
        import hashlib
        cls.tmp = tempfile.TemporaryDirectory()
        r = cls.root = cls.tmp.name
        git(r, "init", "-q", "-b", "main")
        git(r, "config", "user.email", "t@t"); git(r, "config", "user.name", "t")
        write(r, "store/seeds.json", {"problems": []})
        git(r, "add", "-A"); git(r, "commit", "-qm", "main")
        git(r, "checkout", "-q", "--orphan", "proposals"); git(r, "rm", "-rqf", ".")
        res = {"task": "optdigits", "extracted": True, "extract": "extracted", "reproduced": True, "valid": True,
               "mean": 0.5, "se": 0.1}
        pi = json.dumps({"task": "optdigits", "split": "dev", "n": 2, "score_bits": "AQ=="})   # 1,0
        good = hashlib.sha256(pi.encode()).hexdigest()
        rec = {"name": None, "status": "verified", "original_run": "46531420485", "replay_commit": "87af666", "replay_reported": {"software": {"gcc": "13"}},
               "peritem": {"sha256": good}}
        counter = {"reps": [{"stdout_sha256": "a" * 64}], "inputs": {}}

        def bound(d):   # what recover.py's check binds: result.json and every file under records/, as they are now
            rs = os.path.join(d, "records")
            return {"result.json": hashlib.sha256(open(os.path.join(d, "result.json"), "rb").read()).hexdigest(),
                    "records": {f: hashlib.sha256(open(os.path.join(rs, f), "rb").read()).hexdigest()
                                for f in sorted(os.listdir(rs))} if os.path.isdir(rs) else {}}
        for k, (result, recovery) in enumerate([
                (res, rec),                                                   # 0: verified, admitted
                (res, dict(rec, status="unverified")),                        # 1: no original records to compare
                (res, dict(rec, peritem={"sha256": "0" * 64})),               # 2: names other bytes
                (dict(res, mean=0.9), rec),                                   # 3: averages to another mean
                (res, "{not json"),                                           # 4: damaged recovery record
                (res, None),                                                  # 5: scored with K125, no recovery
                (res, dict(rec, peritem="x")),                                # 6: malformed: not a crash
                (res, dict(rec, name="prop-7-0")),                            # 7: another proposal's record
                (res, rec),                                                   # 8: rescored after the check, same mean
                (res, rec),                                                   # 9: a counter record changed after it
                (res, rec),                                                   # 10: with records, unchanged: admitted
                (res, rec),                                                   # 11: odd record names: read whole, admitted
                (res, None),                                                  # 12: a spaced name, no recovery: no crash
                (res, rec),                                                   # 13: no bound, a newline in a name: refused
                (res, rec),                                                   # 14: bound null, a newline in a name: refused
                (res, rec),                                                   # 15: a name ending in CR: read whole, admitted
                (res, rec)]):                                                 # 16: a submodule under records/: refused
            d = os.path.join(r, "proposals", f"prop-7-{k}")
            write(r, f"proposals/prop-7-{k}/result.json", result)
            write(r, f"proposals/prop-7-{k}/peritem.json", pi)
            if k in (9, 10):
                write(r, f"proposals/prop-7-{k}/records/prop-7-{k}-n2-aaaa.json", counter)
            if k in (11, 12):   # agent check of 04cf140: a space, a quote or a non-ASCII letter crashed the build
                for odd in ("a b.json", 'q"uote.json', "\u00e9.json"):
                    write(r, f"proposals/prop-7-{k}/records/{odd}", counter)
            if isinstance(recovery, dict) and recovery.get("name", 0) is None:
                recovery = dict(recovery, name=f"prop-7-{k}")
            if k in (13, 14):
                write(r, f"proposals/prop-7-{k}/records/a\nb.json", counter)
            if k == 15:
                write(r, f"proposals/prop-7-{k}/records/x.json\r", counter)
            if isinstance(recovery, dict):
                recovery = dict(recovery, bound=bound(d))
                if k == 13:
                    del recovery["bound"]
                if k == 14:
                    recovery["bound"] = None
            if recovery is not None:
                write(r, f"proposals/prop-7-{k}/recovery.json", recovery)
            if k == 8:   # GPT #298: the original changes between the check and the store, keeping its mean
                write(r, f"proposals/prop-7-{k}/result.json", dict(res, ir_per_item=111))
            if k == 9:
                write(r, f"proposals/prop-7-{k}/records/prop-7-{k}-n2-aaaa.json", dict(counter, reps=[{"stdout_sha256": "b" * 64}]))
        git(r, "add", "-A")
        # 16: a submodule (gitlink) beside the records the check bound: cat-file has no body for it
        main_oid = subprocess.run(["git", "-C", r, "rev-parse", "main"], capture_output=True, text=True).stdout.strip()
        git(r, "update-index", "--add", "--cacheinfo", f"160000,{main_oid},proposals/prop-7-16/records/sub")
        git(r, "commit", "-qm", "proposals")
        git(r, "checkout", "-q", "main")
        cls.db = build.build(r, os.path.join(r, "forge.db"))

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        cls.tmp.cleanup()

    def test_software_only_when_it_reads_as_a_dict(self):
        self.assertEqual([build._software(r) for r in ({"replay_reported": 7}, {"replay_reported": {"software": "x"}},
                                                         {}, {"replay_reported": {"software": {"gcc": "13"}}})],
                         [None, None, None, {"gcc": "13"}])

    def test_only_a_verified_recovery_of_these_bytes_is_admitted(self):
        items = dict(self.db.execute("select part, count(*) from item group by part").fetchall())
        self.assertEqual(items, {"part:prop-7-0": 2, "part:prop-7-5": 2, "part:prop-7-10": 2, "part:prop-7-11": 2,
                                 "part:prop-7-12": 2, "part:prop-7-15": 2})
        skipped = dict(self.db.execute("select path, reason from skipped").fetchall())
        self.assertEqual({k.split(":", 1)[1]: v for k, v in skipped.items()}, {
            f"proposals/prop-7-{k}/peritem.json": "recovered per-item scores not verified" for k in (1, 2, 3, 4, 6, 7, 8, 9, 13, 14, 16)})
        self.assertEqual(self.db.execute("select part, original_run, replay_commit, status, software from recovery order by part").fetchall(),
                         [(f"part:prop-7-{k}", "46531420485", "87af666", "verified", '{"gcc": "13"}') for k in (0, 10, 11, 15)])
        # the measure itself is the original record's, recovered or not
        self.assertEqual(self.db.execute("select count(*) from measure where part like 'part:prop-7-%'").fetchone(), (17,))


def plan(seq, text="", **kw):
    return {"seq": seq, "kind": "plan", "written_at": f"2026-12-0{seq}T00:00:00Z", "prev": None,
            "body": {"by": "p", "claim": "c", "verdict_due": "2026-12-20", "notes": text, **kw}}


def verdict(seq, pseq, outcome, notes=""):
    return {"seq": seq, "kind": "verdict", "written_at": f"2026-12-0{seq}T00:00:00Z", "prev": None,
            "body": {"by": "v", "outcome": outcome, "plan": {"seq": pseq, "sha256": "x"}, "notes": notes}}


CARD = """# Literature card {id}: Does X beat Y?

Made by the queue worker (P7 in P8). **Not yet judged by Claude.**

## Reported (2)
- **result**: a. \u2014 "q" [paper: T, 2023; https://doi.org/10.1/a]
- **result**: b. \u2014 "q" [paper: U, 2024; https://arxiv.org/abs/1 and https://doi.org/10.1/a]

## Measured (1)
- **result**: c. \u2014 "q" [paper: V; see P21 for use]

## Open questions (the reader's; not checked)
- What?

Sources read: 9 (paper 9). Claims dropped by the script check: 3; by the second model: 1.
"""



class Ingest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        r = cls.root = cls.tmp.name
        write(r, "store/seeds.json", {"problems": []})
        write(r, "tasks/t/card.json", {"kind": "k", "checker": "label", "baselines": ["majority"]})
        write(r, "runner/results/a/dev-t.json", result("t", "dev", "1", {"a": ([1, 0], 5)}))
        write(r, "ledger/entries/000001.json", plan(1))
        write(r, "ledger/entries/000002.json", plan(2, "Our rule forecasts m near 0.90 and outcome 3 (fails by 0.1)."))
        write(r, "ledger/entries/000003.json", verdict(3, 2, "fail", "online mean m=0.94 here"))
        write(r, "ledger/entries/000004.json", verdict(4, 1, "pass"))
        write(r, "ledger/entries/000005.json", {"seq": 5, "kind": "orphan", "written_at": "2026-12-05T00:00:00Z",
                                                "prev": None, "body": {"reason": "run attested entry 2 again"}})
        write(r, "ledger/entries/000006.json", plan(6))
        write(r, "ledger/entries/000007.json", "{not json")
        write(r, "ledger/entries/000008.json", verdict(8, 99, "pass"))
        write(r, "ledger/entries/000010.json", {"seq": 10, "kind": "verdict", "written_at": "2026-12-01T00:00:00Z",
                                                "body": {"by": "v", "outcome": "pass"}})  # no plan at all
        write(r, "ledger/entries/000009.json", {"seq": 9, "kind": "mystery", "written_at": "z", "body": {}})
        write(r, "research/cards/Q1.md", CARD.format(id="Q1"))
        write(r, "research/cards/R2.md", "no header here\n")
        write(r, "research/cards/R3.md", CARD.format(id="R9"))
        cls.db = build.build(r, os.path.join(r, "forge.db"))

    @classmethod
    def tearDownClass(cls):
        cls.db.close(); cls.tmp.cleanup()

    def q(self, sql, *a):
        return self.db.execute(sql, a).fetchall()

    def test_ledger_entries_and_plan_verdict_link(self):
        self.assertEqual(self.q("select kind, count(*) from ledger_entries group by 1"),
                         [("orphan", 1), ("plan", 3), ("verdict", 2)])
        self.assertEqual(self.q("select p.seq, v.seq, v.outcome from ledger_entries p left join ledger_entries v"
                                " on v.plan_seq=p.seq where p.kind='plan' order by 1"),
                         [(1, 4, "pass"), (2, 3, "fail"), (6, None, None)])

    def test_forecast_joined_to_verdict(self):
        f = self.q("select plan_seq, value, predicted_outcome, verdict_seq, verdict_outcome, actual from forecasts")
        self.assertEqual(f, [(2, 0.9, 3, 3, "fail", 0.94)])
        self.assertAlmostEqual(self.q("select abs_error from forecasts")[0][0], 0.04)

    def test_bad_ledger_entries_are_debt(self):
        self.assertEqual(dict(self.q("select path, reason from skipped where path like 'ledger/%'")), {
            "ledger/entries/000007.json": "malformed ledger entry",
            "ledger/entries/000008.json": "verdict names no ingested plan",
            "ledger/entries/000009.json": "unknown ledger kind",
            "ledger/entries/000010.json": "verdict names no ingested plan"})

    def test_research_card_parsed(self):
        self.assertEqual(self.q("select id, title, judged_by_claude, claims, claims_dropped, sources_read, urls, items,"
                                " made_by from research_cards"),
                         [("Q1", "Does X beat Y?", 0, 3, 4, 9, 2, "P21", "the queue worker (P7 in P8)")])

    def test_malformed_cards_are_debt(self):
        self.assertEqual(dict(self.q("select path, reason from skipped where path like 'research/%'")), {
            "research/cards/R2.md": "research card has no header",
            "research/cards/R3.md": "research card id differs from file name"})

    def test_typed_edges(self):
        e = lambda rel: self.q("select src, dst, recorded_at from edges where rel=? order by 1, 2", rel)
        self.assertEqual(e("grades"), [("verdict:3", "plan:2", "2026-12-03T00:00:00Z"),
                                       ("verdict:4", "plan:1", "2026-12-04T00:00:00Z")])
        self.assertEqual(e("graded_by")[0][:2], ("plan:1", "verdict:4"))
        self.assertEqual(e("attests"), [("orphan:5", "plan:2", "2026-12-05T00:00:00Z")])
        self.assertEqual(e("evaluates"), [("part:a", "task:t", None)])
        self.assertEqual(e("baseline_of"), [("part:majority", "task:t", None)])
        self.assertEqual(self.q("select src, dst from edges where rel='informs' order by 2"),
                         [("card:Q1", "item:P21"), ("card:Q1", "queue:Q1")])
        # a two-hop graph query: which parts were evaluated on tasks... and which plans passed
        self.assertEqual(self.q("select g.dst from edges g join ledger_entries v on 'verdict:'||v.seq=g.src"
                                " where g.rel='grades' and v.outcome='pass'"), [("plan:1",)])

    def test_query_summaries(self):
        self.assertEqual(query.ledger(self.db)["entries"], {"orphan": 1, "plan": 3, "verdict": 2})
        self.assertEqual(query.cards(self.db)["cards"], 1)
        self.assertEqual(query.edge_counts(self.db)["grades"], 2)

    def test_rebuild_is_idempotent(self):
        dump = lambda db: {t: sorted(map(repr, db.execute(f"select * from {t}"))) for t in
                           ("node", "edge", "edges", "measure", "ledger_entries", "forecasts", "research_cards",
                            "author_cards", "contributions", "skipped")}
        db2 = build.build(self.root, os.path.join(self.root, "forge.db"))  # same path: removed and rewritten
        self.assertEqual(dump(db2), dump(self.db))
        db2.close()


class Seeds(unittest.TestCase):
    def test_parse_both_sources_offline(self):
        raw = {seed.SOURCES["huggingface"]: json.dumps({"pipeline_tag": [{"id": "robotics", "label": "Robotics"}]}),
               seed.SOURCES["openml"]: json.dumps({"task_types": {"task_type": [{"id": "5", "name": "Clustering"}]}})}
        out = seed.build(get=lambda u: raw[u].encode(), today="2026-12-02")
        self.assertEqual([p["id"] for p in out["problems"]], ["hf:robotics", "openml:5"])
        self.assertEqual(len(out["sources"]["openml"]["sha256"]), 64)


class Authors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        r = cls.root = cls.tmp.name
        write(r, "store/seeds.json", {"problems": []})
        write(r, "authors/cards/m1.json", {
            "id": "author:m1", "name": "Model One", "model": "m1", "provider": "p", "kind": "llm",
            "harnesses": ["h"], "roles": ["author"], "first_seen": "2026-12-06", "source": "s",
        })
        write(r, "authors/cards/m2.json", {
            "id": "author:m2", "name": "Model Two", "model": None, "provider": "p", "kind": "agent-harness",
            "harnesses": ["h"], "roles": ["verifier"], "first_seen": "2026-12-06", "source": "s",
        })
        write(r, "authors/cards/idle.json", {
            "id": "author:idle", "name": "Idle", "model": "idle", "provider": "p", "kind": "llm",
            "harnesses": ["h"], "roles": ["coder"], "first_seen": "2026-12-06", "source": "s",
        })
        write(r, "authors/cards/bad_id.json", {
            "id": "author:other", "name": "Bad", "model": "x", "provider": "p", "kind": "llm",
            "harnesses": ["h"], "roles": ["author"], "first_seen": "2026-12-06", "source": "s",
        })
        write(r, "authors/cards/broken.json", "{not json")
        write(r, "authors/log/2026-12-06-run.json", {
            "id": "2026-12-06-run",
            "started_at": "2026-12-06T01:00:00Z",
            "finished_at": "2026-12-06T02:00:00Z",
            "harness": "h",
            "session_ref": "sess-1",
            "context_segment": "initial",
            "via_account": "owner-github-oauth",
            "attribution_source": "owner-declared",
            "summary": "did x",
            "participants": [
                {"author": "author:m1", "role": "author", "targets": ["pr:1", "item:Q1"]},
                {"author": "author:m2", "role": "verifier", "targets": ["pr:1"]},
            ],
            "commits": ["abc"],
            "files": ["a.py"],
        })
        write(r, "authors/log/2026-12-06-plain.json", {
            "id": "2026-12-06-plain",
            "started_at": "2026-12-06T03:00:00Z",
            "finished_at": "2026-12-06T04:00:00Z",
            "harness": "h",
            "summary": "legacy log without optional context fields",
            "participants": [{"author": "author:m1", "role": "integrator", "targets": ["pr:3"]}],
        })
        write(r, "authors/log/2026-12-06-badattr.json", {
            "id": "2026-12-06-badattr",
            "started_at": "2026-12-06T01:00:00Z",
            "finished_at": "2026-12-06T02:00:00Z",
            "harness": "h",
            "attribution_source": "guessed",
            "summary": "bad attribution source",
            "participants": [{"author": "author:m1", "role": "author", "targets": ["pr:4"]}],
        })
        write(r, "authors/log/2026-12-06-unknown.json", {
            "id": "2026-12-06-unknown",
            "started_at": "2026-12-06T01:00:00Z",
            "finished_at": "2026-12-06T02:00:00Z",
            "harness": "h",
            "summary": "missing card",
            "participants": [{"author": "author:ghost", "role": "author", "targets": ["pr:2"]}],
        })
        write(r, "authors/log/2026-12-06-wrongname.json", {"id": "2026-12-06-other"})
        cls.db = build.build(r, os.path.join(r, "forge.db"), ref="nonexistent")

    @classmethod
    def tearDownClass(cls):
        cls.db.close(); cls.tmp.cleanup()

    def test_author_cards_logs_and_edges(self):
        self.assertEqual(self.db.execute("select count(*) from author_cards").fetchone()[0], 3)
        self.assertEqual(self.db.execute("select count(*) from contributions").fetchone()[0], 2)
        self.assertEqual(
            self.db.execute(
                "select id, session_ref, context_segment, via_account, attribution_source"
                " from contributions order by id"
            ).fetchall(),
            [("2026-12-06-plain", None, None, None, None),
             ("2026-12-06-run", "sess-1", "initial", "owner-github-oauth", "owner-declared")],
        )
        self.assertEqual(
            self.db.execute("select src, rel, dst, recorded_at from edges where rel in ('authored','verified') order by 1, 3").fetchall(),
            [("author:m1", "authored", "item:Q1", "2026-12-06T02:00:00Z"),
             ("author:m1", "authored", "pr:1", "2026-12-06T02:00:00Z"),
             ("author:m2", "verified", "pr:1", "2026-12-06T02:00:00Z")],
        )
        s = query.authors(self.db)
        self.assertEqual((s["cards"], s["contributions"], s["sessions"]), (3, 2, 1))
        self.assertEqual(s["by_via_account"], {"owner-github-oauth": 1, "unspecified": 1})
        self.assertEqual(s["by_attribution_source"], {"owner-declared": 1, "unspecified": 1})

    def test_author_node_status(self):
        st = dict(self.db.execute("select id, status from node where axis='author'").fetchall())
        self.assertEqual(st, {"author:m1": "evaluated", "author:m2": "evaluated", "author:idle": "stubbed"})

    def test_bad_authors_are_debt(self):
        sk = dict(self.db.execute("select path, reason from skipped where path like 'authors/%'").fetchall())
        self.assertEqual(sk, {
            "authors/cards/bad_id.json": "author card id differs from file name",
            "authors/cards/broken.json": "malformed author card",
            "authors/log/2026-12-06-badattr.json": "contribution log has unknown attribution_source",
            "authors/log/2026-12-06-unknown.json": "contribution log names unknown author",
            "authors/log/2026-12-06-wrongname.json": "contribution log id differs from file name",
        })

    def test_real_repo_authors_ingest_cleanly(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            db = build.build(repo_root, os.path.join(d, "real.db"), ref="nonexistent")
            try:
                bad = db.execute("select path, reason from skipped where path like 'authors/%'").fetchall()
                self.assertEqual(bad, [])
                # every card and log file in the repo is ingested; counted from disk, since each closeout adds a log
                # (a pinned 5 failed CI on the first closeout after it, PR #425)
                n_cards = len(glob.glob(os.path.join(repo_root, "authors", "cards", "*.json")))
                n_logs = len(glob.glob(os.path.join(repo_root, "authors", "log", "*.json")))
                self.assertGreaterEqual(n_logs, 5)
                self.assertEqual(db.execute("select count(*) from author_cards").fetchone()[0], n_cards)
                self.assertEqual(db.execute("select count(*) from contributions").fetchone()[0], n_logs)
                neon_edges = db.execute(
                    "select count(*) from edges where src='author:gemini-neon' and rel='authored'"
                ).fetchone()[0]
                self.assertEqual(neon_edges, 15)
                carbon_rels = dict(db.execute(
                    "select rel, count(*) from edges where src='author:orchestrator-carbon' group by 1"
                ).fetchall())
                self.assertGreater(carbon_rels.get("authored", 0), 0)
                self.assertGreater(carbon_rels.get("integrated", 0), 0)
                orch_neon_authored = db.execute(
                    "select count(*) from edges where src='author:orchestrator-neon' and rel='authored'"
                ).fetchone()[0]
                self.assertGreater(orch_neon_authored, 0)
            finally:
                db.close()


class PerItem(unittest.TestCase):
    def test_known_answer_and_malformed_line(self):
        with tempfile.TemporaryDirectory() as r:
            path = os.path.join(r, "peritem.json")
            write(r, "peritem.json",
                  '{"task":"optdigits","split":"dev","run_id":"7","candidate":"prop-2-0",'
                  '"mean":0.5,"se":0.1,"ir_per_item":4,"n":2,"score_bits":"AQ=="}\nnot json\n')
            rows, skipped = build.peritem_rows(path)
            self.assertEqual(rows, [
                ("7", "part:prop-2-0", "task:optdigits", "dev", 0, 1),
                ("7", "part:prop-2-0", "task:optdigits", "dev", 1, 0),
            ])
            self.assertEqual(skipped, [(path + ":2", "malformed per-item line")])


class SkippedReport(unittest.TestCase):
    def test_skipped_counts_by_source(self):
        with tempfile.TemporaryDirectory() as r:
            git(r, "init", "-q", "-b", "main")
            git(r, "config", "user.email", "t@t"); git(r, "config", "user.name", "t")
            write(r, "store/seeds.json", {"problems": []})
            for src in ("a", "b"):
                write(r, f"runner/results/{src}/good.json", result("t", "dev", "1", {"p": ([1], 1)}))
                write(r, f"runner/results/{src}/bad.json", "{not json")
            git(r, "add", "-A"); git(r, "commit", "-qm", "fixture")
            db = build.build(r, os.path.join(r, "forge.db"), ref="HEAD")
            try:
                self.assertEqual(build.skipped_report(db), [
                    "skipped runner/results/a: 1",
                    "skipped runner/results/b: 1",
                    "skipped total: 2",
                ])
            finally:
                db.close()

    def test_proposals_group_by_reason(self):
        self.assertEqual(build.skipped_source("proposals:prop-1-0/result.json", "proposal not valid"),
                         "proposals (proposal not valid)")
        self.assertEqual(build.skipped_source("runner/results/a/x.json#p", "no mean"), "runner/results/a")
        db = sqlite3.connect(":memory:")
        try:
            db.execute("create table skipped(path text, reason text)")
            db.executemany("insert into skipped values (?,?)", [
                ("proposals:p1/result.json", "proposal not valid"), ("proposals:p2/result.json", "proposal not valid"),
                ("proposals:p3/result.json", "no per-item scores"), ("runner/results/a/b.json", "not JSON")])
            self.assertEqual(build.skipped_report(db), [
                "skipped proposals (proposal not valid): 2",
                "skipped proposals (no per-item scores): 1",
                "skipped runner/results/a: 1",
                "skipped total: 4",
            ])
        finally:
            db.close()


class Lineage(unittest.TestCase):
    def test_lineage_distilled_into_and_debt(self):
        with tempfile.TemporaryDirectory() as r:
            write(r, "store/seeds.json", {"problems": []})
            write(r, "distill/x/lineage.json", {
                "teacher": "part:label-mlp2l",
                "student": "part:distill-optdigits-stu",
                "rel": "distilled_into",
                "task": "task:optdigits",
                "recorded_at": "2026-12-14T00:00:00Z",
            })
            write(r, "distill/bad/lineage.json", {"teacher": "", "rel": "bogus"})
            db = build.build(r, os.path.join(r, "forge.db"), ref="nonexistent")
            try:
                node_row = db.execute("select id, axis, kind, status from node where id='part:distill-optdigits-stu'").fetchone()
                self.assertEqual(node_row, ("part:distill-optdigits-stu", "part", "distilled", "stubbed"))
                edges = db.execute("select src, rel, dst, recorded_at from edges order by 2, 1").fetchall()
                self.assertEqual(edges, [
                    ("part:distill-optdigits-stu", "derived_from", "part:label-mlp2l", "2026-12-14T00:00:00Z"),
                    ("part:label-mlp2l", "distilled_into", "part:distill-optdigits-stu", "2026-12-14T00:00:00Z"),
                ])
                sk = dict(db.execute("select path, reason from skipped where path like 'distill/%'").fetchall())
                self.assertEqual(sk, {"distill/bad/lineage.json": "malformed lineage record"})
            finally:
                db.close()


class Composition(unittest.TestCase):
    def test_composition_composed_of_and_debt(self):
        with tempfile.TemporaryDirectory() as r:
            write(r, "store/seeds.json", {"problems": []})
            write(r, "compose/optdigits/lineage.json", {
                "part": "part:compose-optdigits-cascade",
                "stages": ["part:distill-optdigits-student-h20", "part:distill-optdigits-exact-f32"],
                "rel": "composed_of",
                "task": "task:optdigits",
                "recorded_at": "2026-12-14T12:00:00Z",
            })
            write(r, "compose/bad/lineage.json", {"part": "", "stages": [], "rel": "bogus"})
            db = build.build(r, os.path.join(r, "forge.db"), ref="nonexistent")
            try:
                node_row = db.execute("select id, axis, kind, status from node where id='part:compose-optdigits-cascade'").fetchone()
                self.assertEqual(node_row, ("part:compose-optdigits-cascade", "part", "composed", "stubbed"))
                edges = db.execute("select src, rel, dst, recorded_at from edges order by 2, 1, 3").fetchall()
                self.assertEqual(edges, [
                    ("part:distill-optdigits-exact-f32", "composed_into", "part:compose-optdigits-cascade", "2026-12-14T12:00:00Z"),
                    ("part:distill-optdigits-student-h20", "composed_into", "part:compose-optdigits-cascade", "2026-12-14T12:00:00Z"),
                    ("part:compose-optdigits-cascade", "composed_of", "part:distill-optdigits-exact-f32", "2026-12-14T12:00:00Z"),
                    ("part:compose-optdigits-cascade", "composed_of", "part:distill-optdigits-student-h20", "2026-12-14T12:00:00Z"),
                ])
                sk = dict(db.execute("select path, reason from skipped where path like 'compose/%'").fetchall())
                self.assertEqual(sk, {"compose/bad/lineage.json": "malformed composition record"})
            finally:
                db.close()


class ExperimentsAndStructuredForecasts(unittest.TestCase):
    def test_ingest_experiments_structured_forecast_and_queries(self):
        import subprocess
        with tempfile.TemporaryDirectory() as r:
            write(r, "store/seeds.json", {"problems": []})
            write(r, "distill/text/lineage.json", {
                "teacher": "part:label-kn",
                "student": "part:label-kn-lut",
                "rel": "distilled_into",
                "recorded_at": "2026-12-15T01:20:00Z",
            })
            write(r, "ledger/entries/000001.json", {
                "seq": 1,
                "kind": "plan",
                "written_at": "2026-12-15T00:00:00Z",
                "body": {"by": "claude", "claim": "c", "forecast": {"value": 0.85, "predicted_outcome": 1, "metric": "acc", "text": "structured forecast"}},
            })
            write(r, "ledger/entries/000002.json", {
                "seq": 2,
                "kind": "verdict",
                "written_at": "2026-12-15T01:00:00Z",
                "body": {"by": "g", "outcome": "pass", "plan": {"seq": 1, "sha256": "x"}, "actual": {"value": 0.88}, "notes": "ok"},
            })
            subprocess.run(["git", "-C", r, "init", "-q"], check=True)
            subprocess.run(["git", "-C", r, "config", "user.name", "t"], check=True)
            subprocess.run(["git", "-C", r, "config", "user.email", "t@t"], check=True)
            subprocess.run(["git", "-C", r, "checkout", "-q", "--orphan", "router-runs"], check=True)
            write(r, "experiments/alpha/111/verdict.json", {
                "name": "alpha",
                "verdict": {"verdict": "holds", "why": "passed rule"},
                "started": "2026-12-15T00:00:00Z",
                "finished": "2026-12-15T00:05:00Z",
                "file_commit": "abc123",
                "content_sha256": "def456",
            })
            write(r, "experiments/bad/222/verdict.json", "{broken")
            subprocess.run(["git", "-C", r, "add", "experiments"], check=True)
            subprocess.run(["git", "-C", r, "commit", "-qm", "rr"], check=True)
            db = build.build(r, os.path.join(r, "forge.db"), ref="nonexistent", router_runs_ref="router-runs")
            try:
                exp_rows = db.execute("select name, run_id, verdict, why from experiments").fetchall()
                self.assertEqual(exp_rows, [("alpha", "111", "holds", "passed rule")])
                self.assertEqual(db.execute("select status from node where id='exp:alpha'").fetchone()[0], "evaluated")
                self.assertEqual(
                    db.execute("select src, rel, dst from edges where rel='measured_in'").fetchall(),
                    [("exp:alpha", "measured_in", "run:111")],
                )
                sk = dict(db.execute("select path, reason from skipped where path like 'router-runs:%'").fetchall())
                self.assertEqual(sk, {"router-runs:experiments/bad/222/verdict.json": "malformed experiment verdict"})
                fc = db.execute("select plan_seq, text, value, predicted_outcome, verdict_seq, verdict_outcome, actual, abs_error from forecasts").fetchone()
                self.assertEqual(fc[:7], (1, "structured forecast", 0.85, 1, 2, "pass", 0.88))
                self.assertAlmostEqual(fc[7], 0.03)
                qexp = query.experiments(db)
                self.assertEqual(qexp["count"], 1)
                self.assertEqual(qexp["by_verdict"], {"holds": 1})
                qlin = query.lineage(db)
                self.assertEqual(len(qlin), 1)
                self.assertEqual(qlin[0]["dst"], "part:label-kn-lut")
            finally:
                db.close()


class ActorsAndLoops(unittest.TestCase):
    """S1-11: multi-level actor_measure, loop_health, fills edges, and zero skipped debt on valid inputs."""

    def test_ingest_actors_and_loops(self):
        with tempfile.TemporaryDirectory() as r:
            write(r, "store/seeds.json", {"problems": []})
            git(r, "init", "-q", "-b", "main")
            git(r, "config", "user.email", "t@t")
            git(r, "config", "user.name", "t")
            write(r, "tasks/t/card.json", {"kind": "k", "checker": "label", "baselines": ["majority"]})
            git(r, "add", "-A")
            git(r, "commit", "-qm", "main")

            # proposals branch with 2 valid/invalid entries -> loop:proposer KEEP
            git(r, "checkout", "-q", "--orphan", "proposals")
            git(r, "rm", "-rqf", ".")
            write(r, "proposals/prop-10-0/result.json", {"task": "t", "valid": True, "mean": 0.9, "se": 0.01})
            write(r, "proposals/prop-10-1/result.json", {"task": "t", "valid": False})
            git(r, "add", "-A")
            git(r, "commit", "-qm", "proposals")

            # pilot branch with queue items: K10 passed via run 500, K11 failed->failed loop via runs 400, 401
            git(r, "checkout", "-q", "--orphan", "pilot/lgn-20261115")
            git(r, "rm", "-rqf", ".")
            write(r, "audit/2026-11-17/queue.json", {"items": [
                {"id": "K10", "status": "done", "where": "PR #10 merged as abcdef1", "touches": ["x.py"], "runs": [
                    {"at": "2026-12-14T10:00:00Z", "worker": "worker-run500", "outcome": "claim", "result": "claimed"},
                    {"at": "2026-12-14T10:02:00Z", "worker": "worker-run500", "outcome": "pr", "result": "PR #10"},
                ]},
                {"id": "K11", "status": "open", "touches": ["y.py"], "runs": [
                    {"at": "2026-12-14T08:00:00Z", "worker": "worker-run400", "outcome": "failed", "result": "err"},
                    {"at": "2026-12-14T09:00:00Z", "worker": "worker-run401", "outcome": "failed", "result": "err"},
                ]},
            ]})
            git(r, "add", "-A")
            git(r, "commit", "-qm", "pilot")

            # worker-runs branch with calls.jsonl (one old call >72h ago, two recent calls)
            git(r, "checkout", "-q", "--orphan", "worker-runs")
            git(r, "rm", "-rqf", ".")
            calls = [
                {"t": "2026-12-01T00:00:00Z", "engine": "openrouter", "model": "m-old:free", "ok": True, "status": 200,
                 "latency_s": 1.0, "usage": {"total_tokens": 100, "cost": 0.0}, "run": "worker-400"},
                {"t": "2026-12-14T10:01:00Z", "engine": "anthropic", "model": "claude-haiku-4-5-20251001", "ok": True,
                 "status": 200, "latency_s": 2.0, "usage": {"input_tokens": 100, "output_tokens": 50, "cost": 0.01},
                 "run": "worker-500"},
                {"t": "2026-12-14T09:00:30Z", "engine": "anthropic", "model": "claude-haiku-4-5-20251001", "ok": False,
                 "status": 429, "latency_s": 0.5, "usage": {"total_tokens": 0, "cost": 0.0}, "run": "worker-401"},
            ]
            write(r, "ledger/calls.jsonl", "\n".join(json.dumps(c) for c in calls) + "\n")
            git(r, "add", "-A")
            git(r, "commit", "-qm", "worker-runs")
            git(r, "checkout", "-q", "main")

            db = build.build(r, os.path.join(r, "forge.db"))
            try:
                rows = query.actors(db)
                wins_72 = {(row["actor"], row["window"]): row for row in rows}
                key_all = ("actor:anthropic:claude-haiku-4-5-20251001", "all")
                key_72 = ("actor:anthropic:claude-haiku-4-5-20251001", "72h")
                self.assertIn(key_all, wins_72)
                self.assertIn(key_72, wins_72)
                self.assertEqual(wins_72[key_72]["calls"], 2)
                self.assertEqual(wins_72[key_72]["ok_calls"], 1)
                self.assertEqual(wins_72[key_72]["verified_passes"], 1)
                self.assertAlmostEqual(wins_72[key_72]["pass_rate"], 0.5)
                self.assertAlmostEqual(wins_72[key_72]["usd_per_pass"], 0.01)
                self.assertNotIn(("actor:openrouter:m-old:free", "72h"), wins_72)
                self.assertIn(("actor:openrouter:m-old:free", "all"), wins_72)

                fills = db.execute("select src, rel, dst from edges where rel='fills' order by src").fetchall()
                self.assertEqual(len(fills), 2)

                lps = {lp["loop"]: lp for lp in query.loops(db)}
                self.assertIn("loop:proposer", lps)
                self.assertEqual(lps["loop:proposer"]["status"], "KEEP")
                self.assertIn("loop:worker", lps)
                self.assertEqual(lps["loop:worker"]["status"], "degraded")
                self.assertEqual(lps["loop:worker"]["detail"]["failed_to_failed_all"], 1)
                d = lps["loop:worker"]["detail"]   # GPT #299: the partial attribution travels with the number
                self.assertEqual(d["joined_calls"] + d["shared_calls"] + d["unmatched_calls"], d["calls_total"])
                self.assertTrue(d["attribution"].startswith("partial"))

                st = db.execute("select status from node where id='actor:anthropic:claude-haiku-4-5-20251001'").fetchone()[0]
                self.assertEqual(st, "evaluated")
                sk_wr = db.execute("select count(*) from skipped where path like '%worker-runs%'").fetchone()[0]
                self.assertEqual(sk_wr, 0)
            finally:
                db.close()

    def test_actor_attribution_separates_claim_checker_and_unconfirmed_pr(self):
        with tempfile.TemporaryDirectory() as r:
            git(r, "init", "-q", "-b", "main")
            git(r, "config", "user.email", "t@t")
            git(r, "config", "user.name", "t")
            write(r, "store/seeds.json", {"problems": []})
            write(r, "README.md", "ok\n")
            git(r, "add", "-A")
            git(r, "commit", "-qm", "init")

            git(r, "checkout", "-q", "--orphan", "pilot/lgn-20261115")
            git(r, "rm", "-rqf", ".")
            write(r, "audit/2026-11-17/queue.json", {"items": [
                {"id": "K99", "status": "open", "touches": ["a.py"], "runs": [
                    {"at": "2026-12-14T10:00:00Z", "worker": "worker-900", "outcome": "pr", "result": "PR #900"},
                    {"at": "2026-12-14T10:10:00Z", "worker": "tier-claude-haiku-5-5", "outcome": "redo", "result": "bad"},
                ]},
                {"id": "K98", "status": "done", "touches": ["b.py"], "runs": [
                    {"at": "2026-12-14T11:00:00Z", "worker": "drain-script-run77", "outcome": "decide_done", "to": "done", "result": "closed by rule"},
                ]},
                {"id": "R90", "status": "done", "where": "research/cards/R90.md", "touches": ["research/cards/R90.md"], "runs": [
                    {"at": "2026-12-14T12:00:00Z", "worker": "worker-901", "outcome": "done", "to": "done"},
                ]},
            ]})
            git(r, "add", "-A")
            git(r, "commit", "-qm", "pilot")

            git(r, "checkout", "-q", "--orphan", "worker-runs")
            git(r, "rm", "-rqf", ".")
            calls = [
                {"t": "2026-12-14T10:01:00Z", "engine": "openrouter_paid", "model": "deepseek/deepseek-v4.1-flash-1017",
                 "ok": True, "status": 200, "latency_s": 5.0, "usage": {"cost": 0.005}, "run": "worker-900"},
                {"t": "2026-12-14T12:00:10Z", "engine": "cloudflare", "model": "@cf/openai/gpt-oss-120b",
                 "ok": True, "status": 200, "latency_s": 3.0, "usage": {}, "run": "worker-901"},
                {"t": "2026-12-14T12:00:20Z", "engine": "openrouter", "model": "perplexity/pplx-decider-v1.3:free",
                 "ok": True, "status": 200, "latency_s": 1.0, "usage": {}, "run": "worker-901"},
                {"t": "2026-12-14T12:00:30Z", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b",
                 "ok": True, "status": 200, "latency_s": 2.0, "usage": {}, "run": "worker-901"},
            ]
            write(r, "ledger/calls.jsonl", "\n".join(json.dumps(c) for c in calls) + "\n")
            git(r, "add", "-A")
            git(r, "commit", "-qm", "worker-runs")
            git(r, "checkout", "-q", "main")

            db = build.build(r, os.path.join(r, "forge.db"))
            try:
                rows = {(x["slot"], x["actor"]): x for x in query.actors(db) if x["window"] == "all"}
                self.assertEqual(rows[("coder", "actor:openrouter_paid:deepseek/deepseek-v4.1-flash-1017")]["verified_passes"], 0)
                self.assertEqual(rows[("reader", "actor:cloudflare:@cf/openai/gpt-oss-120b")]["verified_passes"], 1)
                self.assertIn(("claim_checker", "actor:nvidia:nvidia/nemotron-3-ultra-550b-a55b"), rows)
                self.assertEqual(rows[("claim_checker", "actor:nvidia:nvidia/nemotron-3-ultra-550b-a55b")]["verified_passes"], 0)
                lp = {x["loop"]: x for x in query.loops(db)}["loop:worker"]
                self.assertEqual((lp["detail"]["finished_items"], lp["detail"]["drained_items"]), (1, 1))
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
