"""Offline tests for the P5 proposer's extractor and judge. Run: python3 -m unittest runner/proposals/test_proposals.py"""
import contextlib, glob, io, json, os, re, shutil, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract  # noqa: E402
import judge  # noqa: E402
import staged  # noqa: E402

GOOD = "intro\n```hypothesis\nA family.\n```\n```python\ndef main():\n    pass\n```\n```c\nint main(void){return 0;}\n```\n"


class Extract(unittest.TestCase):
    def test_takes_the_three_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(extract.extract(GOOD, d))
            self.assertEqual(sorted(os.listdir(d)), ["README.md", "infer.c", "train.py"])
            self.assertIn("def main", open(os.path.join(d, "train.py")).read())

    def test_refuses_missing_or_oversized(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("missing", extract.extract(GOOD.replace("```c\n", "```cpp\n"), d))
            big = GOOD.replace("    pass", "    pass\n" + "#" * 40001)
            self.assertIn("over", extract.extract(big, d))
            self.assertEqual(os.listdir(d), [])

    def test_first_block_of_a_kind_wins(self):
        two = GOOD + "```python\ndef other():\n    import os\n```\n"
        with tempfile.TemporaryDirectory() as d:
            extract.extract(two, d)
            self.assertNotIn("other", open(os.path.join(d, "train.py")).read())


class PlanDoc(unittest.TestCase):
    def test_plan_says_first_block_of_each_kind(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PLAN.md")
        text = open(path).read()
        self.assertIn("the first fenced block of each kind", text)
        self.assertNotIn("takes exactly the three fenced blocks", text)


def items(scores):
    return [{"score": s} for s in scores]


class ClusteredSE(unittest.TestCase):
    def test_one_writer_per_item_matches_paired(self):
        a, b = items([1, 1, 0, 1, 0, 0, 1]), items([0, 1, 0, 0, 0, 1, 0])
        m, se = judge.paired(a, b)
        cm, cse = judge.clustered_se([x["score"] - y["score"] for x, y in zip(a, b)], list(range(7)))
        self.assertAlmostEqual(cm, m)
        self.assertAlmostEqual(cse, se)

    def test_identical_values_within_writers_widen_the_se(self):
        diffs = [1, 1, 1, 0, 0, 0]
        m, se = judge.paired(items(diffs), items([0] * 6))
        cm, cse = judge.clustered_se(diffs, ["a", "a", "a", "b", "b", "b"])
        self.assertAlmostEqual(cm, m)
        self.assertGreater(cse, se)

    def test_fewer_than_two_writers_is_none(self):
        self.assertIsNone(judge.clustered_se([1, 0, 1], ["a", "a", "a"]))


class Judge(unittest.TestCase):
    def write(self, d, cand, floor, lin, identical=True):
        rep = os.path.join(d, "rep.json"); dev = os.path.join(d, "dev.json")
        json.dump([{"candidate": "p", "identical": identical}, {"candidate": "p", "identical": identical}], open(rep, "w"))
        json.dump({"task": "t", "floor": {"baseline": "majority"}, "candidates": {
            "p": {"items": items(cand), "mean": sum(cand) / len(cand), "se": 0.01, "ir_per_item": 10, "ns_per_item": 1},
            "majority": {"items": items(floor)}, "label-linear": {"items": items(lin)}}}, open(dev, "w"))
        return rep, dev

    def test_valid_and_beats_linear(self):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 90 + [0] * 10, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            v = judge.one("p", "extracted", rep, dev)
            self.assertTrue(v["valid"]); self.assertTrue(v["beats_linear"])

    def test_not_valid_at_the_floor_or_without_reproduction(self):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 20 + [0] * 80, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            self.assertFalse(judge.one("p", "extracted", rep, dev)["valid"])
            rep, dev = self.write(d, [1] * 90 + [0] * 10, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40, identical=False)
            v = judge.one("p", "extracted", rep, dev)
            self.assertFalse(v["reproduced"]); self.assertFalse(v["valid"])
            self.assertFalse(judge.one("p", "not extracted: missing", rep, dev)["valid"])

    def test_the_task_bar_is_judged_where_one_is_set(self):   # P5d: label-kn on text
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 90 + [0] * 10, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            self.assertNotIn("beats_bar", judge.one("p", "extracted", rep, dev))   # task "t" has no bar
            r = json.load(open(dev)); r["task"] = "text"
            for bar, beats in (([1] * 95 + [0] * 5, False), ([1] * 70 + [0] * 30, True)):
                r["candidates"]["label-kn"] = {"items": items(bar)}
                json.dump(r, open(dev, "w"))
                v = judge.one("p", "extracted", rep, dev)
                self.assertEqual((v["bar"], v["beats_bar"]), ("label-kn", beats))
            del r["candidates"]["label-kn"]; json.dump(r, open(dev, "w"))
            self.assertNotIn("beats_bar", judge.one("p", "extracted", rep, dev))   # bar not scored: no verdict

    def test_unequal_item_lists_are_not_valid(self):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 90, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            v = judge.one("p", "extracted", rep, dev)
            self.assertFalse(v["valid"]); self.assertIn("judge_error", v)

    def test_wilson(self):
        lo, hi = judge.wilson(25, 30)
        self.assertAlmostEqual(lo, 0.664, places=2)




class TestStaged(unittest.TestCase):
    def test_eliminates_dip_per_item(self):
        scores = {'dip': [-1.0]*10 + [1.0]*50 + [0.0]*420,
                  'flat': [0.0]*480}
        out = staged.staged_select(scores, [60, 120, 240, 480])
        self.assertNotIn('dip', out['survivors'])
        self.assertIn('flat', out['survivors'])
        self.assertEqual(out['eliminated_at'].get('dip'), 0)
        self.assertLess(out['scored_items'], 16 * 480)

    def test_scored_items_counts_before_keep(self):
        total = 64
        scores = {f'c{i}': [-1.0] * total for i in range(15)}
        scores['best'] = [1.0] * total
        folds = [16, 32, 64]
        self.assertLess(staged.scored_items(scores, folds), 16 * total)
        self.assertIn('best', staged.staged_select(scores, folds)['survivors'])


class TestPacket(unittest.TestCase):
    def test_four_keys_dev_record_only(self):
        import builtins, struct
        from unittest import mock
        import packet
        with tempfile.TemporaryDirectory() as d:
            out, task = os.path.join(d, "out"), os.path.join(d, "task")
            os.makedirs(os.path.join(out, "records")); os.makedirs(task)
            items = [{"score": 1}, {"score": 0}, {"score": 0}]
            json.dump({"n": 3, "candidates": {"p": {"items": items, "ir_per_item": 12.5}}}, open(os.path.join(out, "dev.json"), "w"))
            open(os.path.join(out, "dev.txt"), "w").write("\n".join(f"l{i}" for i in range(50)))
            rec = lambda c: {"reps": [{"counts": dict({k: c for k in packet.MISSES}, Ir=99)}]}
            json.dump(rec(7), open(os.path.join(out, "records", "p-n3-" + "a" * 16 + ".json"), "w"))
            test_rec = os.path.join(out, "records", "p-n9-" + "b" * 16 + ".json")   # a test-split record beside it
            json.dump(rec(1), open(test_rec, "w"))
            for split in ("dev", "test"):
                open(os.path.join(task, f"{split}.key"), "wb").write(b"".join(struct.pack("<I", 1) + x for x in (b"a", b"b", b"a")))
            champ = os.path.join(d, "champ.c"); open(champ, "w").write("int main(void){return 0;}")
            seen, real = [], builtins.open
            def spy(f, *a, **k):
                seen.append(os.path.abspath(f)); return real(f, *a, **k)
            with mock.patch("builtins.open", spy):
                pk = packet.build(out, task, champ, "p")
            self.assertEqual(set(pk), {"stderr_tail", "counts", "clusters", "champion_source"})
            self.assertEqual(pk["counts"], {"instructions": 12.5, "cache": {k: 7 for k in packet.MISSES}})
            self.assertEqual(pk["clusters"], {"b": [1], "a": [2]})
            self.assertEqual(len(pk["stderr_tail"]), 40)
            self.assertNotIn(os.path.abspath(test_rec), seen)
            self.assertNotIn(os.path.join(task, "test.key"), seen)


class TestBoardPending(unittest.TestCase):
    def test_not_scored_is_excluded_and_listed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, extract, valid in [("a", "extracted", True), ("b", "not scored", False), ("c", "not extracted: x", False)]:
                os.makedirs(os.path.join(d, name))
                json.dump({"name": name, "extract": extract, "extracted": extract == "extracted", "reproduced": valid,
                           "valid": valid, "beats_linear": False}, open(os.path.join(d, name, "result.json"), "w"))
            self.assertEqual(judge.board(d), (2, 1))
            text = open(os.path.join(d, "LEADERBOARD.md")).read()
            self.assertIn("Proposals: 2. Valid: 1", text)
            self.assertIn("pending a rescore, not counted): b.", text)

    def test_distinct_designs(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ["a", "b", "c"]:
                os.makedirs(os.path.join(d, name))
                json.dump({"name": name, "extract": "extracted", "extracted": True, "reproduced": True,
                           "valid": True, "beats_linear": False}, open(os.path.join(d, name, "result.json"), "w"))
            for name in ["a", "b"]:
                open(os.path.join(d, name, "train.py"), "w").write("def main():\n    pass\n")
                open(os.path.join(d, name, "infer.c"), "w").write("int main(void){return 0;}\n")
            open(os.path.join(d, "c", "train.py"), "w").write("def main():\n    return 1\n")
            open(os.path.join(d, "c", "infer.c"), "w").write("int main(void){return 1;}\n")
            judge.board(d)
            text = open(os.path.join(d, "LEADERBOARD.md")).read()
            self.assertIn("Distinct designs: 2 (of 3 valid)", text)


class TestFrontWholeRun(unittest.TestCase):
    """2026-11-22 (F054, decided by data): the front ranks whole-run Ir/item; an old result with only the marginal count
    that the marginal count puts on the front is listed for a rescore, not dropped."""
    def r(self, name, mean, marg, whole=None, task="t"):
        v = {"name": name, "task": task, "valid": True, "mean": mean, "se": 0.01, "ir_per_item": marg}
        return dict(v, ir_per_item_with_startup=whole) if whole else v

    def test_front_uses_whole_run(self):
        # b is cheaper only at the margin (work moved into startup): it must not dominate a on the whole-run count
        rs = [self.r("a", 0.90, 500, 600), self.r("b", 0.90, 100, 5000), self.r("c", 0.80, 50, 60)]
        self.assertEqual(judge.front(rs), {"a", "c"})
        self.assertEqual(judge.recount(rs), set())

    def test_old_results_compete_by_a_lower_bound(self):
        # review 2026-11-22: leaving old results out put points on the front that they beat. Startup here is 100/item,
        # so old's bound is 200 and old2's 150: both beat new (600); new is provisional, not front.
        rs = [self.r("new", 0.90, 500, 600), self.r("old", 0.90, 100), self.r("old2", 0.95, 50)]
        self.assertEqual(judge.fronts(rs), (set(), {"new"}, {"old2"}))
        # a new result beaten by a measured one is neither front nor provisional
        rs.append(self.r("best", 0.99, 10, 40))
        self.assertEqual(judge.fronts(rs), ({"best"}, set(), set()))

    def test_old_front_point_listed_for_rescore(self):
        rs = [self.r("a", 0.90, 500, 600), self.r("old", 0.95, 400), self.r("old2", 0.80, 900)]
        self.assertEqual(judge.fronts(rs), (set(), {"a"}, {"old"}))   # old's bound 500 beats a's 600
        with tempfile.TemporaryDirectory() as d:
            for x in rs:
                os.makedirs(os.path.join(d, x["name"]))
                json.dump(dict(x, extract="extracted", extracted=True, reproduced=True, beats_linear=False),
                          open(os.path.join(d, x["name"], "result.json"), "w"))
            judge.board(d)
            text = open(os.path.join(d, "LEADERBOARD.md")).read()
        self.assertIn("front column 'rescore'): 1 (old). Beaten only by those, so decided by their rescore (front column "
                      "'provisional'): 1.", text)
        self.assertIn("| 600 | 500 |  | provisional |", text)
        self.assertIn("| old | t | True | True | True | 0.9500 ± 0.0100 |  |  | 400 |  | rescore |", text)



class TestOwnFault(unittest.TestCase):
    """A missing reproduce/dev json after the candidate's own crash is not valid; an infrastructure gap stays not scored."""
    def run_one(self, rep_log=None, dev_log=None, rep_json=False):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = os.path.join(d, "reproduce.json"), os.path.join(d, "dev.json")
            if rep_log is not None:
                open(os.path.join(d, "reproduce.txt"), "w").write(rep_log)
            if dev_log is not None:
                open(os.path.join(d, "dev.txt"), "w").write(dev_log)
            if rep_json:
                json.dump([{"candidate": "p-1", "identical": True}], open(rep, "w"))
            return judge.one("p-1", "extracted", rep, dev, "adult")

    def test_train_traceback_is_not_valid(self):
        log = ('FAILED: p-1 on adult: train.py exited 1:\nTraceback (most recent call last):\n'
               '  File "/w/train.py", line 69, in main\nIndexError: shape mismatch\n')
        v = self.run_one(rep_log=log)
        self.assertEqual(v["extract"], "extracted")
        self.assertFalse(v["valid"])
        self.assertIn("train.py exited 1", v["failed_why"])

    def test_infer_exit_after_reproduction_is_not_valid(self):
        for log in ("FAILED: p-1: infer exited 139\n", "FAILED: p-1: output is malformed: 0 records, expected 6513\n",
                    "FAILED: p-1: timer output limit exceeded (16777216 bytes)\n"):
            v = self.run_one(dev_log=log, rep_json=True)
            self.assertEqual(v["extract"], "extracted", log)
            self.assertTrue(v["reproduced"])
            self.assertFalse(v["valid"])

    def test_long_traceback_and_forged_lines(self):
        # the frame scrolled out of run.py's 2000-byte tail: the exception line still decides
        v = self.run_one(rep_log="FAILED: p-1 on adult: train.py exited 1:\n" + "x" * 3000 + "\nIndexError: bad\n")
        self.assertEqual(v["extract"], "extracted")
        # the candidate printing a FAILED line inside its own stderr is not read: only the first FAILED line counts
        v = self.run_one(rep_log="FAILED: p-1: timer failed (exit 1)\nFAILED: p-1: infer exited 1\n")
        self.assertEqual(v["extract"], "not scored")

    def test_infrastructure_stays_not_scored(self):
        for log in (None, "", "FAILED: p-1: timer failed (exit 1): jail\n", "FAILED: p-1 on adult: train.py exited 137:\nKilled\n",
                    "FAILED: p-10: infer exited 3\n", "FAILED: p-1: infer exited 137\n",
                    "FAILED: p-1: the timer did not filter its child (pids 2)\n",
                    "FAILED: p-1: checker rejected the output (exit 1): boom\n",
                    'FAILED: p-1 on adult: train.py exited 1:\n  File "/w/train.py", line 1\nModuleNotFoundError: No module named numpy\n',
                    'FAILED: p-1 on adult: train.py exited 1:\n  File "/w/train.py", line 1\nMemoryError\n',
                    "FAILED: output is malformed: 0 records, expected 6513\n", "FAILED: p-1: checker gave 5 scores for 6 items\n", "pip: 503 Service Unavailable\n"):
            v = self.run_one(rep_log=log)
            self.assertEqual(v["extract"], "not scored", log)

    def test_dev_json_without_this_candidate(self):
        # backtest 2026-12-29 (blind test g046): dev.json written, no scores for this candidate. Before the fix it counted
        # as not valid without its log being read; now its own failure line decides, as for a missing dev.json (F038)
        with tempfile.TemporaryDirectory() as d:
            rep, dev = os.path.join(d, "reproduce.json"), os.path.join(d, "dev.json")
            json.dump([{"candidate": "p-1", "identical": True}], open(rep, "w"))
            json.dump({"task": "adult", "floor": {"baseline": "b"}, "candidates": {"b": {"items": [0.5, 0.5]}}}, open(dev, "w"))
            v = judge.one("p-1", "extracted", rep, dev, "adult")
            self.assertEqual(v["extract"], "not scored")
            self.assertFalse(v["valid"])
            self.assertEqual(v["not_scored_why"], "no entry for this candidate in dev.json")
            self.assertEqual(v["not_scored_log"], "dev.txt missing")   # kept: unresolved, not shown innocent
            open(os.path.join(d, "dev.txt"), "w").write("FAILED: p-1: infer exited 139\n")
            v = judge.one("p-1", "extracted", rep, dev, "adult")
            self.assertEqual(v["extract"], "extracted")
            self.assertIn("infer exited 139", v["failed_why"])

    def test_dev_json_entry_with_no_items_or_an_empty_list(self):
        # GPT's review of #984: an omitted items field and an empty list are told apart, and neither counts as not valid
        # through a judge_error (an empty list raised in paired())
        with tempfile.TemporaryDirectory() as d:
            rep, dev = os.path.join(d, "reproduce.json"), os.path.join(d, "dev.json")
            json.dump([{"candidate": "p-1", "identical": True}], open(rep, "w"))
            open(os.path.join(d, "dev.txt"), "w").write("scoring adult\nkilled\n")
            for entry, why in (({"mean": 0.5}, "no items field"), ({"items": []}, "an empty items list"),
                               (42, "is a int, not an object")):   # GPT's second pass: a non-object entry raised TypeError
                json.dump({"task": "adult", "floor": {"baseline": "b"},
                           "candidates": {"b": {"items": [0.5, 0.5]}, "p-1": entry}}, open(dev, "w"))
                v = judge.one("p-1", "extracted", rep, dev, "adult")
                self.assertEqual(v["extract"], "not scored", entry)
                self.assertIn(why, v["not_scored_why"])
                self.assertNotIn("judge_error", v)
                self.assertEqual(v["not_scored_log"], "dev.txt: no FAILED line (2 lines)")


def tb312(src, n=6, expr=None, shapes="(3,) (3,5)"):
    """The log of a run that stopped on line n of src at expr (default: the first V[...] on it), with the traceback as Python
    3.12 prints it and run.py keeps it. Written out by hand: CPython 3.11 to 3.13 underline a failing subscript with ~ under
    the indexed value and ^ from its "[" to its "]" (KnownFix.test_the_recorded_logs_are_what_numpy_reports runs it for real)."""
    line = src.split("\n")[n - 1].lstrip(" \t")
    m = expr or re.search(r"[A-Za-z_][\w.]*\[[^\[\]]*\]", line)
    expr = m if isinstance(m, str) else m and m.group(0)
    k, v = (line.index(expr), expr.index("[")) if expr else (0, 0)
    under = f'    {" " * k}{"~" * v}{"^" * (len(expr) - v)}\n' if expr else ""   # no subscript on the line: nothing to underline here
    return ('FAILED: p-1-0 on adult: train.py exited 1:\nTraceback (most recent call last):\n  File "/w/train.py", line 9, in <module>\n'
            f'    main()\n  File "/w/train.py", line {n}, in main\n    {line}\n{under}'
            f"IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes {shapes} \n")


class KnownFix(unittest.TestCase):
    """2026-12-22: 444 of 5,655 answered proposals stopped on W[np.arange(d), X.T]; the error names both shapes, so there is one fix."""
    SRC = ("import numpy as np\ndef main():\n    d, n = 3, 5\n    X = np.arange(n * d).reshape(n, d) % 4\n    W = np.arange(d * 4.0).reshape(d, 4)\n"
           "    lin = 'né' and W[np.arange(d), X.T].sum(axis=0)\n    return lin\n")
    LOG = tb312(SRC)

    def test_the_repaired_line_means_what_was_meant(self):
        import known_fix as K
        try:
            import numpy as np
        except ImportError:
            self.skipTest("no numpy")
        run = lambda src: (lambda ns: (exec(src, ns), ns["main"]())[1])({})
        with self.assertRaisesRegex(IndexError, r"shapes \(3,\) \(3,5\)"):
            run(self.SRC)
        fix = K.find(self.SRC, self.LOG)
        self.assertEqual((fix["line"], fix["after"]), (6, "lin = 'né' and W[np.arange(d)[:, None], X.T].sum(axis=0)"))
        got = run(K.apply(self.SRC, [fix]))
        X, W = np.arange(15).reshape(5, 3) % 4, np.arange(12.0).reshape(3, 4)
        self.assertEqual(list(got), [sum(W[j, X[i, j]] for j in range(3)) for i in range(5)])   # each item: the sum over its own features

    def test_no_edit_where_another_reading_is_possible(self):
        import known_fix as K
        ok = lambda src=self.SRC, log=None, expr=None: K.find(src, log or tb312(src, expr=expr)) is not None   # the log of that program
        self.assertTrue(ok())
        self.assertFalse(ok(log=self.LOG.replace("(3,) (3,5)", "(5,) (3,5)")))      # arange counts the other axis: would have run, or is another slip
        self.assertFalse(ok(log=self.LOG.replace("(3,) (3,5)", "(3,) (3,3)")))
        self.assertFalse(ok(log=self.LOG.replace("(3,) (3,5)", "(3,) (4,5)")))
        self.assertFalse(ok(log=self.LOG.replace("line 6", "line 5")))              # nothing of the kind on the line that stopped
        self.assertFalse(ok(log=self.LOG.replace("line 6", "line 7")))
        self.assertFalse(ok(log="killed")); self.assertFalse(ok(src="def (:\n", log=self.LOG)); self.assertFalse(ok(log=self.LOG.split("IndexError")[0]))
        self.assertFalse(ok(self.SRC.replace("X.T]", "X.T] + W[np.arange(d), X.T]")))   # two on the line: which one stopped?
        self.assertFalse(ok(self.SRC.replace("np.arange(d), X.T", "np.arange(0, d), X.T")))
        self.assertFalse(ok(self.SRC.replace("np.arange(d), X.T", "idx, X.T")))
        self.assertFalse(ok(self.SRC.replace("W[np.arange(d), X.T]", "W[(np.arange(d),)]")))
        self.assertFalse(ok(self.SRC.replace("np.arange(d)", "np.arange(d, dtype=int)")))   # not among the forms seen: left alone
        self.assertFalse(ok(self.SRC.replace("X.T].sum(axis=0)", "X.T].sum(axis=0) + P[idx, X.T]").replace("W[np.arange(d), X.T]", "W[idx, X.T] + P[np.arange(n), y]")))   # the other index stopped it
        self.assertFalse(ok(self.SRC.replace("X.T].sum(axis=0)", "X.T].sum(axis=0) + P[idx, X.T]").replace("W[np.arange(d), X.T]", "W[idx, X.T] + P[np.arange(n), y]"),
                            expr="P[np.arange(n), y]"))   # even where the traceback shows it, if another index on the line may raise it
        self.assertTrue(ok(self.SRC.replace("sum(axis=0)", "sum(axis=0) + W[0, 1] + W[:, k]")))   # these cannot raise a broadcast error
        self.assertTrue(ok(self.SRC.replace("    return lin\n", "    g = W[np.arange(d), X.T]\n    return lin\n")))   # the same slip on another line
        # the index spans two lines: Python 3.12 underlines the first line to its end (all ^), 3.13 both lines; where it ends is
        # not shown in 3.12, and 3.13's second line is not an underline of the first: no edit (version 2 made one)
        two = self.SRC.replace("W[np.arange(d), X.T]", "W[np.arange(\n        d), X.T]")
        head = "    lin = 'né' and W[np.arange(\n"
        for marks in (" " * 15 + "^" * 12, " " * 15 + "~^^^^^^^^^^^\n            d), X.T]\n    ^^^^^^^^^^^^^^^^"):
            self.assertIsNone(K.find(two, tb312(self.SRC).replace("    lin = 'né' and W[np.arange(d), X.T].sum(axis=0)\n", head).replace(
                " " * 15 + "~" + "^" * 19, marks)), marks)

    # GPT's review of #700 (2026-12-23), each reproduced with numpy 2.5.3; the logs are as run.py records them
    CHAINED = ("import numpy as np\ndef main():\n    d = 3\n    X = np.zeros((7, d), dtype=int)\n    W = np.zeros((d, 8))\n"
               "    try:\n        return W[np.arange(d), X.T]\n    except IndexError:\n        return W[np.arange(d), np.array([0, 1, 999])]\nmain()\n")
    CHAINED_LOG = ('FAILED: p-1-0 on adult: train.py exited 1:\nTraceback (most recent call last):\n  File "/w/train.py", line 7, in main\n'
                   "    return W[np.arange(d), X.T]\n           ~^^^^^^^^^^^^^^^^^^^\n"
                   "IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (3,) (3,7) \n\n"
                   "During handling of the above exception, another exception occurred:\n\nTraceback (most recent call last):\n"
                   '  File "/w/train.py", line 10, in <module>\n    main()\n    ~~~~^^\n  File "/w/train.py", line 9, in main\n'
                   "    return W[np.arange(d), np.array([0, 1, 999])]\n           ~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
                   "IndexError: index 999 is out of bounds for axis 1 with size 8\n")
    TUPLE = ("import numpy as np\ndef main():\n    d = 3\n    X = np.zeros((7, d), dtype=int)\n    W = np.zeros((d, 8))\n"
             "    idx = (np.arange(d), X.T)\n    return (np.arange(d), X.T), W[idx]\nmain()\n")
    TUPLE_LOG = ('FAILED: p-1-0 on adult: train.py exited 1:\nTraceback (most recent call last):\n  File "/w/train.py", line 8, in <module>\n'
                 '    main()\n    ~~~~^^\n  File "/w/train.py", line 7, in main\n    return (np.arange(d), X.T), W[idx]\n'
                 "                                ~^^^^^\n"
                 "IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (3,) (3,7) \n")

    def crash(self, src):
        """The log of src run as train.py with this numpy, as run.py keeps it; skips without numpy."""
        import subprocess
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("no numpy")
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "train.py"), "w").write(src)
            r = subprocess.run([sys.executable, "-I", "train.py"], cwd=d, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 1, r.stderr)
        return "FAILED: p-1-0 on adult: train.py exited 1:\n" + r.stderr.replace(os.path.join(d, "train.py"), "/w/train.py")[-2000:]

    def test_only_the_error_that_ended_the_run_is_repaired(self):
        import known_fix as K
        self.assertIsNone(K.find(self.CHAINED, self.CHAINED_LOG))   # it ended on index 999, which no edit of line 9 is for
        self.assertIsNone(K.terminal(self.CHAINED_LOG))
        self.assertIsNone(K.find(self.CHAINED, self.CHAINED_LOG.replace("During handling of the above exception, another exception occurred",
                                                                         "The above exception was the direct cause of the following exception")))
        cut = self.CHAINED_LOG[self.CHAINED_LOG.index("During handling"):].replace("Traceback (most recent call last):\n", "")
        self.assertIsNone(K.find(self.CHAINED, cut))                 # the last header cut off: not known which error ended it
        a, b = "return W[np.arange(d), X.T]", "return W[np.arange(d), np.array([0, 1, 999])]"
        swapped = self.CHAINED.replace(a, "@").replace(b, a).replace("@", b)   # the shape error now comes last, on line 9
        ua, ub = "~" + "^" * 19 + "\n", "~" + "^" * 37 + "\n"   # their underlines as printed
        log = self.CHAINED_LOG.replace(a + "\n           " + ua, "@").replace(b + "\n           " + ub, a + "\n           " + ua).replace(
            "@", b + "\n           " + ub).replace("index 999 is out of bounds for axis 1 with size 8",
                                                     "shape mismatch: indexing arrays could not be broadcast together with shapes (3,) (3,7) ")
        self.assertEqual(log.count(ua) + log.count(ub), 2)
        self.assertEqual(K.terminal(log), (9, ("3", "3", "7")))      # bound to the frame of its own traceback
        self.assertEqual(K.find(swapped, log)["after"], "return W[np.arange(d)[:, None], X.T]")
        self.assertIsNone(K.find(self.SRC, self.LOG.replace("\nIndexError", '\nFile "/usr/lib/numpy/x.py", line 3, in f\nIndexError')))   # raised elsewhere
        self.assertIsNone(K.find(self.SRC, self.LOG.replace("(3,5) ", "(3,5) (3,)")))   # three index arrays
        # caught and printed (traceback.print_exc()), then the run ended another way: not the error that stopped it
        self.assertIsNotNone(K.find(self.SRC, self.LOG))
        for tail in ("\nKilled", "\ngiving up: out of time\n", "\nexit -9\n"):
            self.assertIsNone(K.find(self.SRC, self.LOG.rstrip("\n") + tail), tail)

    def test_only_the_indexing_itself_is_edited(self):
        import known_fix as K
        self.assertIsNone(K.find(self.TUPLE, self.TUPLE_LOG))   # the tuple literal on the line is not what stopped it, W[idx] is
        line = "    lin = 'né' and W[np.arange(d), X.T].sum(axis=0)\n"
        ok = lambda new, expr=None: K.find(self.SRC.replace(line, new), tb312(self.SRC.replace(line, new), expr=expr)) is not None
        self.assertTrue(ok("    lin = 'né' and W[np.arange(d), X.T, :].sum(axis=0)\n"))   # slices and constants may follow
        self.assertTrue(ok("    lin = W[()] + W[np.arange(d), X.T] + W[-1, :]\n", "W[np.arange(d), X.T]"))   # these cannot raise it
        self.assertFalse(ok("    lin = W[()] + W[np.arange(d), X.T] + W[-1, :]\n", "W[()]"))   # but the traceback says that one did
        for new in ("    lin = W[np.arange(d), X.T, c].sum(axis=0)\n",          # c may be an array
                    "    lin = V[c][np.arange(d), X.T].sum(axis=0)\n",          # V[c]: c may hold index arrays
                    "    lin = W[np.arange(d), X.T].sum(axis=0) + W[idx]\n",
                    "    lin = (np.arange(d), X.T)\n",                          # no indexing at all
                    "    np.add.at(G, (np.arange(d), X.T), W[np.arange(d), X.T])\n",   # ufunc.at indexes too: which one stopped?
                    "    lin = W[np.arange(d), *X.T].sum(axis=0)\n"):
            self.assertFalse(ok(new), new)

    def test_the_recorded_logs_are_what_numpy_reports(self):
        import known_fix as K
        for src, log in ((self.CHAINED, self.CHAINED_LOG), (self.TUPLE, self.TUPLE_LOG)):
            live = self.crash(src)
            self.assertEqual([l for l in live.split("\n") if l.strip().strip("~^")], [l for l in log.split("\n") if l.strip().strip("~^")])
            self.assertIsNone(K.find(src, live))

    # GPT's review #237 of #700 (2026-12-25), reproduced on Python 3.12.16 / NumPy 2.3.5: the call stopped, not the W[...] beside it
    GETITEM = ("import numpy as np\nimport operator\nd,n=3,5\nX=np.zeros((n,d),dtype=int); Y=np.zeros((d,d),dtype=int)\n"
               "W=np.zeros((d,d)); V=W.copy()\nprint(operator.getitem(V, (np.arange(d), X.T)), W[np.arange(d), Y.T])\n")
    GETITEM_LOG = ('FAILED: p-1-0 on adult: train.py exited 1:\nTraceback (most recent call last):\n  File "/w/train.py", line 6, in <module>\n'
                   "    print(operator.getitem(V, (np.arange(d), X.T)), W[np.arange(d), Y.T])\n"
                   "          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"   # 3.11 and 3.12; 3.13 prints ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^
                   "IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (3,) (3,5) \n")
    CHAIN = ("import numpy as np\nd, n = 3, 5\nX = np.arange(n * d).reshape(n, d) % 4\nW = np.arange(d * 4.0).reshape(d, 4)\n"
             "Z = W[np.arange(d), X.T].T.astype(np.float32)\nprint(Z.sum())\n")

    def test_only_the_subscript_the_traceback_underlines_is_edited(self):
        import known_fix as K
        self.assertIsNone(K.find(self.GETITEM, self.GETITEM_LOG))   # version 2 edited W[np.arange(d), Y.T], which ran
        self.assertIsNone(K.find(self.GETITEM, self.GETITEM_LOG.replace(" " * 10 + "^" * 40, " " * 10 + "~" * 16 + "^" * 24)))   # as 3.13 prints it
        self.assertIsNone(K.find(self.GETITEM, self.GETITEM_LOG.replace(" " * 10 + "^" * 40 + "\n", "")))   # no underline: not shown which
        # had the traceback underlined W[...] itself, that would have been what stopped, and the edit right
        self.assertEqual(K.find(self.GETITEM, self.GETITEM_LOG.replace(" " * 10 + "^" * 40, " " * 52 + "~" + "^" * 19))["col"], 62)
        alone = self.GETITEM.replace("operator.getitem(V, (np.arange(d), X.T))", "V[np.arange(d), X.T]")
        self.assertIsNone(K.find(alone, tb312(alone, 6, "V[np.arange(d), X.T]").replace("line 6, in main", "line 6, in <module>")))   # two of the
        # kind on the line: version 2 made no edit, and its guards stay though the underline now says which
        # the canonical line: as numpy's own log shows it, also with the chain after the subscript (underlined: the subscript only)
        self.assertEqual(K.find(self.CHAIN, tb312(self.CHAIN, 5))["after"], "Z = W[np.arange(d)[:, None], X.T].T.astype(np.float32)")
        for wrong in ("~" * 20, "~^" + "^" * 19, "^" * 20, " ~" + "^" * 19, "~" + "^" * 18, "~" + "^" * 19 + "~~"):   # any other span: no edit
            self.assertIsNone(K.find(self.CHAIN, tb312(self.CHAIN, 5).replace("~" + "^" * 19 + "\n", wrong + "\n")), wrong)
        # the printed line has to be the line of this train.py: a log of another text is not evidence about this one
        self.assertIsNone(K.find(self.CHAIN.replace("Z = W", "Z  = W"), tb312(self.CHAIN, 5)))
        self.assertIsNone(K.find(self.CHAIN.replace("Z = W", "Z = 1 and W"), tb312(self.CHAIN, 5)))
        tab = self.CHAIN.replace("reshape(d, 4)\n", "reshape(d, 4)\nif 1:\n").replace("Z = W", "  \tZ = W")
        self.assertEqual(K.find(tab, tb312(self.CHAIN, 5).replace("line 5,", "line 6,"))["col"], 3 + len("Z = W[np.arange(d)"))   # its indent is not printed
        wide = self.CHAIN.replace("Z = W", "Z = '日' and W")   # a terminal may print it two columns wide: not counted on
        self.assertIsNone(K.find(wide, tb312(wide, 5)))
        self.assertIsNotNone(K.find(wide.replace("日", "é"), tb312(wide.replace("日", "é"), 5)))
        cut = tb312(self.CHAIN, 5).replace("    ~" + "^" * 19 + "\n", "    ~" + "^" * 19 + "\n    x = 1\n")   # more under the frame
        self.assertIsNone(K.find(self.CHAIN, cut))

    def test_numpy_underlines_what_it_stopped_on(self):
        """The fixtures run for real with this Python and numpy: the same lines, the same underline where 3.11 to 3.13 agree."""
        import known_fix as K
        live = self.crash(self.GETITEM)
        self.assertEqual([l for l in live.split("\n") if l.strip().strip("~^")], [l for l in self.GETITEM_LOG.split("\n") if l.strip().strip("~^")])
        self.assertIsNone(K.find(self.GETITEM, live))
        for src, n in ((self.CHAIN, 5), (self.SRC + "main()\n", 6)):
            live, mine = self.crash(src), tb312(src, n)
            under = lambda log: [l for l in log.split("\n") if l.strip() and not l.strip().strip("~^")][-1]   # the innermost frame's underline
            self.assertEqual(under(live), under(mine))
            self.assertIn(mine[mine.index("\n", mine.index("line %d," % n)):], live)   # the frame's line, underline and error
            fix = K.find(src, live)
            self.assertEqual(fix, K.find(src, mine))
            fixed = K.apply(src, [fix])
            with tempfile.TemporaryDirectory() as d:
                open(os.path.join(d, "train.py"), "w").write(fixed)
                self.assertEqual(subprocess.run([sys.executable, "-I", "train.py"], cwd=d, capture_output=True).returncode, 0)

    def test_edits_are_data_and_are_checked(self):
        import subprocess
        import known_fix as K
        fix = K.find(self.SRC, self.LOG)
        for bad in (dict(fix, insert="; import os"), dict(fix, col=3), dict(fix, col=10 ** 6), dict(fix, line=0), dict(fix, line=99), dict(fix, line="6"), {},
                    dict(fix, version=1), dict(fix, rule="x"), dict(fix, sha256_after="0" * 64),
                    {k: v for k, v in fix.items() if not k.startswith("sha256")}):   # an edit not pinned to its text is not trusted
            self.assertIsNone(K.apply(self.SRC, [bad]), bad)
        self.assertEqual(K.apply(self.SRC, []), self.SRC)
        self.assertIsNone(K.apply(self.SRC, 5))
        other = self.SRC.replace("W[np.arange(d), X.T]", "W[np.square(d), X.T]")   # same bytes before the edit, another program
        self.assertEqual(len(other), len(self.SRC))
        self.assertIsNone(K.apply(other, [fix]))
        self.assertIsNone(K.apply(self.SRC, [fix, fix]))   # each edit only on the text it was made on
        with tempfile.TemporaryDirectory() as d:
            reply = f"```hypothesis\nx\n```\n```python\n{self.SRC}```\n```c\nint main(void){{return 0;}}\n```\n"
            self.assertIsNone(extract.extract(reply, d, [fix]))
            self.assertIn("np.arange(d)[:, None], X.T]", open(os.path.join(d, "train.py")).read())
            self.assertEqual(extract.extract(reply, d, [dict(fix, line=2)]), "fixes.json does not fit this reply")
            r = os.path.join(d, "r", "reply.md"); os.makedirs(os.path.dirname(r)); open(r, "w").write(reply.replace("np.arange(d), X.T", "np.square(d), X.T"))
            json.dump([fix], open(os.path.join(d, "r", "fixes.json"), "w"))
            cli = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract.py"), r, os.path.join(d, "c")],
                                 capture_output=True, text=True)
            self.assertEqual((cli.returncode, cli.stdout.strip()), (1, "not extracted: fixes.json does not fit this reply"))   # fails closed
            for text, want in ((json.dumps([fix, fix]), {"fixes": 2, "after_repair": True}), ("[]", {"fixes": 0, "after_repair": False}), ("[", {}), ("5", {})):
                open(os.path.join(d, "fixes.json"), "w").write(text)
                self.assertEqual(judge.repaired(d), want)

    def test_the_list_names_the_runs_a_rescore_would_repair(self):
        import contextlib, io
        import known_fix as K
        with tempfile.TemporaryDirectory() as d:
            for name, log, fixed in (("prop-9-0", self.LOG, False), ("prop-10-1", self.LOG, False), ("prop-10-0", self.LOG, False), ("prop-11-0", self.LOG, True), ("prop-12-0", "killed", False)):
                os.makedirs(os.path.join(d, name))
                open(os.path.join(d, name, "reproduce.txt"), "w").write(log)
                open(os.path.join(d, name, "reply.md"), "w").write(f"```hypothesis\nx\n```\n```python\n{self.SRC}```\n```c\nint main(void){{return 0;}}\n```\n")
                if fixed:
                    open(os.path.join(d, name, "fixes.json"), "w").write("[]")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(K.main(["list", d]), 0)
            self.assertEqual(out.getvalue(), "10 prop-10-0 prop-10-1\n9 prop-9-0\n")   # the newest run first

    def test_the_scoring_step_repairs_and_every_reader_gets_the_repaired_program(self):
        """The step's own shell, with a stub in place of the jail that stops like numpy does until both lines are right."""
        import subprocess
        try:
            import yaml
        except ImportError:
            self.skipTest("no yaml")
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        steps = yaml.safe_load(open(os.path.join(root, ".github", "workflows", "propose.yml")))["jobs"]["score"]["steps"]
        sh = next(s["run"] for s in steps if "reproduce and score" in s.get("name", ""))
        src = self.SRC.replace("    return lin\n", "    grad = W[np.arange(d), X.T]\n    return lin\n")
        stub = ("#!/bin/bash\nif [ \"$2\" = tasks/build.py ]; then exit 0; fi\nc=runner/candidates/prop-77-0/train.py; echo \"$2\" >> \"$RUNNER_TEMP/calls\"\n"
                "[ \"$2\" = reproduce ] || exit 1\nout=; while [ $# -gt 0 ]; do [ \"$1\" = --out ] && out=$2; shift; done\n"
                "n=$(grep -n 'arange(d), X.T' $c | head -1 | cut -d: -f1)\nexport LC_ALL=C.UTF-8\n"   # ${#p} counts the characters of 'né'
                "if [ -n \"$n\" ]; then l=$(sed -n \"${n}p\" $c | sed 's/^ *//'); p=${l%%W\\[np.arange*}\n"   # the line and its underline as Python prints them
                "printf 'FAILED: prop-77-0 on adult: train.py exited 1:\\nTraceback (most recent call last):\\n  File \"/w/train.py\", line %s, in main\\n    %s\\n    %*s~^^^^^^^^^^^^^^^^^^^\\n"
                "IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (3,) (3,5) \\n' $n \"$l\" ${#p} ''; exit 1; fi\n"
                "[ -n \"$STILL\" ] && { echo 'FAILED: prop-77-0 on adult: train.py exited 1:'; echo 'ValueError: x'; exit 1; }\necho '[{\"candidate\": \"prop-77-0\", \"identical\": true}]' > \"$out\"\n")
        for still, runs, late in (("", 3, 0), ("1", 3, 0), ("", 1, 900)):
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(os.path.join(d, "w", "runner", "candidates"))   # the step writes here; the rest is the repository itself
                for p in ("runner/proposals", "router", "tasks", "worker", "runner/candidates/label-linear"):
                    os.symlink(os.path.join(root, p), os.path.join(d, "w", p))
                out, tmp = os.path.join(d, "w", "out", "0"), os.path.join(d, "t")
                os.makedirs(out); os.makedirs(os.path.join(tmp, "venv", "bin")); os.makedirs(os.path.join(tmp, "built", "adult"))
                open(os.path.join(out, "task"), "w").write("adult")
                open(os.path.join(out, "reply.md"), "w").write(f"```hypothesis\nx\n```\n```python\n{src}```\n```c\nint main(void){{return 0;}}\n```\n")
                open(os.path.join(tmp, "venv", "bin", "python"), "w").write(stub); os.chmod(os.path.join(tmp, "venv", "bin", "python"), 0o755)
                r = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", f"SECONDS={late}\n{sh}"], cwd=os.path.join(d, "w"), capture_output=True, text=True, timeout=120,
                                   env=dict(os.environ, K="0", SRC="77", RUNNER_TEMP=tmp, STILL=still))
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                self.assertEqual(open(os.path.join(tmp, "calls")).read().split().count("reproduce"), runs)
                res = json.load(open(os.path.join(out, "result.json")))
                if late:   # 15 minutes gone: two more trainings might not fit into the job
                    self.assertNotIn("fixes", res); self.assertFalse(os.path.exists(os.path.join(out, "fixes.json")))
                    continue
                first = first if still else res
                fixes = json.load(open(os.path.join(out, "fixes.json")))
                self.assertEqual((res["fixes"], res["after_repair"], [f["line"] for f in fixes], res["reproduced"]), (2, True, [6, 7], not still))
                self.assertEqual(fixes[1]["sha256_before"], fixes[0]["sha256_after"])   # a chain, each edit on the text the last one left
                # the model's own crash is kept beside the last run's log, and the reruns' cost is in the result
                self.assertIn("shapes (3,) (3,5)", open(os.path.join(out, "reproduce.0.txt")).read())
                self.assertIn("line 6,", open(os.path.join(out, "reproduce.0.txt")).read())
                self.assertEqual(res["repair_cost"]["reruns"], 2)
                self.assertGreaterEqual(res["repair_cost"]["cpu_s"], 0.0)
                scored = open(os.path.join(d, "w", "runner", "candidates", "prop-77-0", "train.py")).read()
                again = subprocess.run([sys.executable, "-I", os.path.join(root, "runner", "proposals", "extract.py"), os.path.join(out, "reply.md"), os.path.join(d, "again")],
                                       capture_output=True, text=True)
                self.assertEqual((again.stdout.strip(), open(os.path.join(d, "again", "train.py")).read()), ("extracted", scored))
                self.assertIn("W[np.arange(d), X.T]", open(os.path.join(out, "reply.md")).read())   # the model's own words stay
        with tempfile.TemporaryDirectory() as d:
            for k, r in enumerate((first, dict(first, valid=True, mean=0.86, se=0.004, ir_per_item=100.0, ir_per_item_with_startup=447.0),
                                   dict(first, valid=True, mean=0.80, se=0.004, ir_per_item=900.0, ir_per_item_with_startup=1200.0))):   # the last is beaten by the second
                os.makedirs(os.path.join(d, f"prop-77-{k}")); json.dump(dict(r, name=f"prop-77-{k}", extract="extracted"), open(os.path.join(d, f"prop-77-{k}", "result.json"), "w"))
            judge.board(d)
            self.assertIn("with fixes.json applied): 3, valid 2, on the front prop-77-1.", open(os.path.join(d, "LEADERBOARD.md")).read())

    def test_a_replay_that_does_not_fit_is_not_a_failed_idea(self):
        """GPT review of #700: recorded edits refused on replay say the record no longer fits, nothing about the proposal."""
        v = judge.one("prop-1-0", "not extracted: fixes.json does not fit this reply", "x/reproduce.json", "x", "adult")
        self.assertEqual((v["extract"], v["not_scored_why"]), ("not scored", "fixes.json does not fit this reply"))
        self.assertEqual(judge.one("prop-1-0", "not extracted: missing block(s): c", "x/reproduce.json", "x", "adult")["extract"],
                         "not extracted: missing block(s): c")   # the model's own missing block is still its own
        with tempfile.TemporaryDirectory() as d:
            json.dump([{}], open(os.path.join(d, "fixes.json"), "w"))
            json.dump({"reruns": 1, "wall_s": 41.5, "cpu_s": 39.0}, open(os.path.join(d, "repair_cost.json"), "w"))
            self.assertEqual(judge.repaired(d), {"fixes": 1, "after_repair": True, "repair_cost": {"reruns": 1, "wall_s": 41.5, "cpu_s": 39.0}})

    def test_the_rerun_cost_counts_only_timings(self):
        """Separate review of ecb6c27fe: bash writes "Killed" into the same file; it must not count as a run or as seconds."""
        import subprocess
        try:
            import yaml
        except ImportError:
            self.skipTest("no yaml")
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sh = next(s["run"] for s in yaml.safe_load(open(os.path.join(root, ".github", "workflows", "propose.yml")))["jobs"]["score"]["steps"]
                  if "reproduce and score" in s.get("name", ""))
        awk = next(l for l in sh.split("\n") if "repair_cost.json" in l and "awk" in l).strip()
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "out", "0"))
            open(os.path.join(d, "out", "0", "times.txt"), "w").write(
                "T 10.0 9.0 0.5\nstep.sh: line 157: 24641 Killed  run.py reproduce\nT 12.5 11.0 0.5\nT 1.0 0.5 0.25\n")
            subprocess.run(["bash", "-c", f"k=0\n{awk}"], cwd=d, check=True)
            self.assertEqual(json.load(open(os.path.join(d, "out", "0", "repair_cost.json"))), {"reruns": 2, "wall_s": 13.5, "cpu_s": 12.2})

    def test_a_refused_replay_is_said_whatever_the_prefix(self):
        import subprocess
        v = judge.one("p", "not extracted: cut off by the model's output limit; fixes.json does not fit this reply", "x/r.json", "x", "adult")
        self.assertEqual(v["extract"], "not scored")
        with tempfile.TemporaryDirectory() as d:
            reply = os.path.join(d, "reply.md")
            open(reply, "w").write(f"```hypothesis\nx\n```\n```python\n{self.SRC}```\n```c\nint main(void){{return 0;}}\n```\n")
            open(os.path.join(d, "fixes.json"), "w").write("{not json")
            cli = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract.py"), reply, os.path.join(d, "o")],
                                 capture_output=True, text=True)
            self.assertEqual((cli.returncode, cli.stdout.strip()), (1, "not extracted: fixes.json does not fit this reply"))   # no traceback
            self.assertFalse(os.path.exists(os.path.join(d, "o", "train.py")))

    def test_the_model_crash_log_is_recorded(self):
        import propose
        w = open(os.path.join(propose.ROOT, ".github", "workflows", "propose.yml")).read()
        self.assertIn("for f in task prompt.md reply.md fixes.json reproduce.0.txt reproduce.txt ", w)
        self.assertIn('rm -f "$d/fixes.json" "$d/reproduce.0.txt"', w)

    def test_the_edits_travel_with_the_reply(self):
        """Without them the record keeps, and a confirmation runs, another program than the one that was scored."""
        import propose, subprocess
        w = {n: open(os.path.join(propose.ROOT, ".github", "workflows", n + ".yml")).read() for n in ("propose", "confirm")}
        self.assertRegex(w["propose"], r'rm -f "\$d/fixes\.json"[^\n]*\n\s+for f in task prompt\.md reply\.md fixes\.json ')
        loop = w["confirm"][w["confirm"].index("for p in $PROPS; do"):]
        loop = loop[:loop.index("\n          done") + len("\n          done")]
        import known_fix as K
        reply = f"```hypothesis\nx\n```\n```python\n{self.SRC}```\n```c\nint main(void){{return 0;}}\n```\n"
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=d, check=True, capture_output=True)
            git("init", "-q")
            for p, fixes in (("prop-1-0", [K.find(self.SRC, self.LOG)]), ("prop-1-1", None)):
                os.makedirs(os.path.join(d, "proposals", p))
                open(os.path.join(d, "proposals", p, "reply.md"), "w").write(reply)
                if fixes:
                    json.dump(fixes, open(os.path.join(d, "proposals", p, "fixes.json"), "w"))
            git("add", "-A"); git("commit", "-qm", "x"); git("fetch", "-q", ".", "HEAD")   # as the step does: it leaves FETCH_HEAD
            os.makedirs(os.path.join(d, "runner", "candidates")); os.symlink(os.path.join(propose.ROOT, "runner", "proposals"), os.path.join(d, "runner", "proposals"))
            r = subprocess.run(["bash", "-eo", "pipefail", "-c", loop], cwd=d, capture_output=True, text=True, env=dict(os.environ, PROPS="prop-1-0 prop-1-1", RUNNER_TEMP=os.path.join(d, "t")))
            self.assertEqual((r.returncode, r.stdout.split("\n")[:2]), (0, ["prop-1-0: extracted", "prop-1-1: extracted"]), r.stderr)
            got = [open(os.path.join(d, "runner", "candidates", p, "train.py")).read() for p in ("prop-1-0", "prop-1-1")]
            self.assertEqual([g.count("np.arange(d)[:, None], X.T]") for g in got], [1, 0])

    def test_it_stops_at_the_limit(self):
        import known_fix as K
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "train.py"), "w").write(self.SRC); log, out = os.path.join(d, "log"), os.path.join(d, "f.json")
            open(log, "w").write(self.LOG)
            last = {"sha256_after": K.sha(self.SRC)}   # train.py is what the last recorded edit left
            json.dump([{}] * 7 + [last], open(out, "w"))
            self.assertEqual(K.main([d, log, out]), 1)
            self.assertEqual(open(os.path.join(d, "train.py")).read(), self.SRC)
            json.dump([{}] * 6 + [{"sha256_after": K.sha("x")}], open(out, "w"))
            self.assertEqual(K.main([d, log, out]), 1)    # it is not: the chain would not replay
            self.assertEqual(open(os.path.join(d, "train.py")).read(), self.SRC)
            json.dump([{}] * 6 + [last], open(out, "w"))
            self.assertEqual(K.main([d, log, out]), 0)


class TestRepair(unittest.TestCase):
    def test_baseline_invalid_makes_one_call(self):
        import repair
        calls = []

        def call(prompt):
            calls.append(prompt)
            return "bad"

        out = repair.run_arm("baseline", call, "P", lambda reply: "not usable")
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["calls"], 1)
        self.assertFalse(out["valid"])
        self.assertEqual(out["error"], "not usable")

    def test_packet_invalid_twice_makes_two_calls(self):
        import repair
        calls = []

        def call(prompt):
            calls.append(prompt)
            return "bad"

        out = repair.run_arm("packet", call, "P", lambda reply: "not usable")
        self.assertEqual(len(calls), 2)
        self.assertEqual(out["calls"], 2)
        self.assertFalse(out["valid"])
        self.assertEqual(out["error"], "not usable")
        self.assertEqual(calls[1], "P\n\nnot usable")

    def test_packet_invalid_then_valid(self):
        import repair
        calls = []
        replies = iter(["bad", "good"])

        def call(prompt):
            calls.append(prompt)
            return next(replies)

        def check(reply):
            return None if reply == "good" else "not usable"

        out = repair.run_arm("packet", call, "P", check)
        self.assertEqual(len(calls), 2)
        self.assertEqual(out["calls"], 2)
        self.assertEqual(out["reply"], "good")
        self.assertTrue(out["valid"])
        self.assertIsNone(out["error"])

    def test_packet_valid_first_makes_one_call(self):
        import repair
        calls = []

        def call(prompt):
            calls.append(prompt)
            return "good"

        out = repair.run_arm("packet", call, "P", lambda reply: None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["calls"], 1)
        self.assertTrue(out["valid"])

    def test_unknown_arm_raises(self):
        import repair
        with self.assertRaises(ValueError):
            repair.run_arm("x", lambda prompt: "reply", "P", lambda reply: None)


class SecondModel(unittest.TestCase):
    """2026-12-24: the proposer's one model was gone from its one host, and every batch ended without an answer."""

    def batch(self, script, n=3):
        """One batch in which each call gets the next status of its model's script (the last one repeats), after a second or, for
        (status, seconds), after that many. Returns the models' initials in the order asked, and what each proposal kept: (initial, reply)."""
        from unittest import mock
        import propose as P
        name, asked, clock = {P.MODEL: "N", P.SECOND: "G", P.THIRD: "O"}, [], [0]

        def fake(engine, model, text, max_tokens=0, stream=False, **more):
            left = script[name[model]]
            status = left.pop(0) if len(left) > 1 else left[0]
            status, seconds = status if isinstance(status, tuple) else (status, 1)
            asked.append((name[model], more)); clock[0] += seconds
            self.assertEqual(engine, {"N": "nvidia", "G": "nvidia", "O": "openrouter"}[name[model]])   # the third on another host
            text = {200: "by " + name[model]}.get(status)
            return {"engine": engine, "model": model, "status": abs(status), "ok": text is not None, "text": text, "error": "x", "finish": "stop"}
        models = P.MODELS if "O" in script else P.MODELS[:2]   # a script without "O": the two NVIDIA models alone, as from 12-24
        with tempfile.TemporaryDirectory() as out, mock.patch.object(P.engines, "compat_call", fake), mock.patch.object(P.time, "monotonic", lambda: clock[0]), \
                mock.patch.object(P, "prompt", lambda task, past="": task), mock.patch.object(P, "MODELS", models), contextlib.redirect_stdout(io.StringIO()):
            P.main([out, str(n), "0"])
            read = lambda k, f: open(os.path.join(out, str(k), f)).read()
            self.assertEqual([name[json.loads(l)["model"]] for l in open(os.path.join(out, "calls.jsonl"))], [m for m, _ in asked])   # each call is in the ledger's log
            self.asked, self.took = asked, clock[0]
            return "".join(m for m, _ in asked), [(name[read(k, "model")], read(k, "reply.md")) for k in range(n)]

    def test_when_the_first_model_is_gone_the_second_writes_the_batch(self):
        for status in (404, 400, 0, 503):
            calls, kept = self.batch({"N": [status], "G": [200]})
            self.assertEqual((calls, kept), ("NGGG", [("G", "by G")] * 3))   # the first is not asked again once the second has answered
        self.assertEqual([more for _, more in self.asked], [{}] + [{"effort": "low"}] * 3)

    def test_each_proposal_keeps_its_own_calls_and_its_assignment(self):
        """GPT review #237 (2026-12-25): the attempts behind each proposal, fallbacks included, and every slot's task and arm
        written before the first call, so a batch that stops part way still records what it never asked."""
        from unittest import mock
        import judge
        import propose as P
        name = {P.MODEL: "N", P.SECOND: "G"}
        seen = []

        def fake(engine, model, text, max_tokens=0, stream=False, **more):
            if len(seen) == 3:
                raise RuntimeError("the job died here")
            seen.append(model)
            ok = name[model] == "G"
            return {"model": model, "status": 200 if ok else 503, "ok": ok, "text": "by G" if ok else None, "latency_s": 2.0, "finish": "stop"}
        with tempfile.TemporaryDirectory() as out, mock.patch.object(P.engines, "compat_call", fake), \
                mock.patch.object(P, "prompt", lambda task, past="": task), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                P.main([out, "4", "0"])   # slot 2's call fails, slot 3 is never asked
            man = [json.loads(l) for l in open(os.path.join(out, "manifest.jsonl"))]
            self.assertEqual([(m["k"], m["task"], m["policy"]) for m in man], [(k, P.TASKS[k % 3], P.POLICY) for k in range(4)])
            first = judge.one("prop-9-0", "extracted", os.path.join(out, "0", "reproduce.json"), "x", P.TASKS[0])
            self.assertEqual([(a["model"], a["status"]) for a in first["attempts"]], [(P.MODEL, 503), (P.SECOND, 200)])
            self.assertEqual((first["n_attempts"], first["assignment"]["arm"], first["assignment"]["policy"]), (2, "baseline", P.POLICY))
            lost = judge.one("prop-9-3", "not extracted: no reply.md", os.path.join(out, "3", "reproduce.json"), "x", P.TASKS[0])
            self.assertEqual((lost["extract"], lost["not_scored_why"]), ("not scored", "no reply recorded: the batch stopped before this proposal"))
            self.assertEqual(lost["assignment"]["arm"], "baseline")
            mid = judge.one("prop-9-2", "not extracted: no reply.md", os.path.join(out, "2", "reproduce.json"), "x", P.TASKS[2])
            self.assertIn("during this proposal's call", mid["not_scored_why"])   # its call was under way when the job died
            # the record job rebuilds slots whose replies never arrived from the uploaded manifest alone
            with tempfile.TemporaryDirectory() as rep:
                os.makedirs(os.path.join(rep, "0"))
                open(os.path.join(rep, "0", "task"), "w").write("kept")
                with open(os.path.join(rep, "m.jsonl"), "w") as f:
                    f.write(open(os.path.join(out, "manifest.jsonl")).read() + '{"k": 5, "task": "../x", "arm": "history"}\nnot json\n')
                self.assertEqual(judge.restore(os.path.join(rep, "m.jsonl"), rep), [1, 2, 3])   # slot 0 had its own; bad lines skipped
                self.assertEqual(open(os.path.join(rep, "0", "task")).read(), "kept")
                v = judge.one("prop-9-2", "not scored", os.path.join(rep, "2", "reproduce.json"), "x", P.TASKS[2])
                self.assertEqual((v["extract"], v["assignment"]["arm"], v["not_scored_why"][:17]), ("not scored", "baseline", "no reply recorded"))

    def test_an_unreadable_assignment_is_kept_as_such(self):
        """An assignment.json that is there but cannot be read is never read as a slot of no trial (GPT review #255)."""
        import judge
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "assignment.json"), "w").write("{cut")
            v = judge.one("prop-1-0", "not scored", os.path.join(d, "reproduce.json"), "x", "adult")
            self.assertEqual(v["assignment"], {"arm": None, "history_sha256": None, "policy": None, "unreadable": True})
            os.remove(os.path.join(d, "assignment.json"))
            self.assertNotIn("assignment", judge.one("prop-1-0", "not scored", os.path.join(d, "reproduce.json"), "x", "adult"))

    def test_the_assignment_is_uploaded_before_any_call(self):
        w = open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".github", "workflows", "propose.yml")).read()
        a, up, call = w.index("--assign-only"), w.index("name: assignment"), w.index('propose.py "${args[@]}"')
        self.assertLess(a, up); self.assertLess(up, call)
        self.assertNotIn("NVIDIA_API_KEY", w[w.index("name: assign every slot"):up])   # the key only where calls are made
        self.assertIn('judge.py lost "$man" replies', w)

    def test_an_answer_keeps_the_first_model(self):
        self.assertEqual(self.batch({"N": [200], "G": [200]}), ("NNN", [("N", "by N")] * 3))
        calls, kept = self.batch({"N": [-200], "G": [200]})   # a 200 without text is the model's own failure, not an outage
        self.assertEqual((calls, [m for m, _ in kept]), ("NNN", ["N"] * 3))

    def test_one_bad_moment_of_the_first_does_not_tie_the_batch_to_a_dead_second(self):
        calls, kept = self.batch({"N": [502, 200], "G": [400]})   # separate review of 7b8a3c059: all three were lost
        self.assertEqual((calls, [m for m, _ in kept]), ("NGNN", ["G", "N", "N"]))
        self.assertTrue(judge.no_reply(kept[0][1]).startswith("no model reply: status 400"))

    def test_when_neither_answers_it_is_still_an_outage(self):
        calls, kept = self.batch({"N": [404], "G": [503]})
        self.assertEqual(calls, "NGNGNG")
        self.assertTrue(all((judge.no_reply(r) or "").startswith("no model reply: status 503") for _, r in kept), kept)

    def test_a_slow_outage_fits_the_job(self):
        cut, slow = (0, 601.3), (200, 600.3)   # a call cut at the time limit, and an answer just before it
        for script, calls, kept in (({"N": [cut], "G": [200]}, "NGGG", "GGG"),   # the outage of 2026-12-23, 12:11Z to 22:09Z
                                    ({"N": [cut], "G": [slow]}, "NGGG", "GGG"),
                                    ({"N": [cut], "G": [cut]}, "NGNG", "..."),
                                    ({"N": [404, 200], "G": [slow, cut]}, "NGGNN", "GNN"),   # review of 885107510: two were lost with the first model well again
                                    ({"N": [slow, slow, cut], "G": [slow]}, "NNNG", "NNG")):
            asked, got = self.batch(script)
            self.assertEqual((asked, "".join("." if judge.no_reply(r) else m for m, r in got)), (calls, kept))
            self.assertLessEqual(self.took, 41.5 * 60)   # propose.yml gives the job 45 minutes

    def test_every_order_of_answers_and_outages_fits_the_job(self):
        import itertools
        answer, refused, cut = (200, 5), (404, 1), (0, 601.3)
        for n in (1, 2, 3):
            for seq in itertools.product((answer, refused, cut), repeat=min(2 * n, 4)):
                calls = list(seq) + [refused] * 6   # both models draw from one list: what matters is which call comes when
                asked, got = self.batch({"N": calls, "G": calls}, n)
                used = (list(seq) + [refused] * 6)[:len(asked)]
                lost = sum(judge.no_reply(r) is not None for _, r in got)
                self.assertLessEqual(self.took, 600 * (n + 1) + 90, seq)
                self.assertEqual(used.count(answer), n - lost, seq)   # no answer is thrown away
                if used.count(cut) < 2:   # up to one long wait, a proposal is lost only if both models left it, never for want of time
                    self.assertGreaterEqual(len(used) - used.count(answer), 2 * lost, seq)

    def test_the_third_is_asked_only_when_neither_nvidia_model_answers(self):
        """Owner 2026-12-25, "good to have both": GLM stays second; the free model on OpenRouter is asked when both NVIDIA models are out."""
        self.assertEqual(self.batch({"N": [200], "G": [200], "O": [200]}), ("NNN", [("N", "by N")] * 3))
        self.assertEqual(self.batch({"N": [503], "G": [200], "O": [200]}), ("NGGG", [("G", "by G")] * 3))
        calls, kept = self.batch({"N": [503], "G": [504], "O": [200]})   # NVIDIA down: the other host writes the batch
        self.assertEqual((calls, kept), ("NGOOO", [("O", "by O")] * 3))
        self.assertEqual([more for _, more in self.asked], [{}, {"effort": "low"}] + [{"effort": "low"}] * 3)
        calls, kept = self.batch({"N": [404], "G": [503], "O": [429]})
        self.assertEqual(calls, "NGONGONGO")
        self.assertTrue(all((judge.no_reply(r) or "").startswith("no model reply: status 429") for _, r in kept), kept)

    def test_with_three_every_order_of_answers_and_outages_fits_the_job(self):
        import itertools
        answer, refused, cut = (200, 5), (404, 1), (0, 601.3)
        for n in (1, 2, 3):
            for seq in itertools.product((answer, refused, cut), repeat=min(3 * n, 5)):
                calls = list(seq) + [refused] * 9   # the three draw from one list: what matters is which call comes when
                asked, got = self.batch({"N": calls, "G": calls, "O": calls}, n)
                used = (list(seq) + [refused] * 9)[:len(asked)]
                lost = sum(judge.no_reply(r) is not None for _, r in got)
                self.assertLessEqual(self.took, 600 * (n + 1) + 90, seq)   # propose.yml gives the job 45 minutes
                self.assertEqual(used.count(answer), n - lost, seq)   # no answer is thrown away
                if used.count(cut) < 2:   # up to one long wait, a proposal is lost only if all three left it
                    self.assertGreaterEqual(len(used) - used.count(answer), 3 * lost, seq)

    def test_the_result_names_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            for model in ("nvidia/nemotron-3.5-super-vl:free", None):
                if model:
                    open(os.path.join(d, "model"), "w").write(model + "\n")
                else:
                    os.unlink(os.path.join(d, "model"))   # a proposal from before this change
                subprocess.run([sys.executable, "-I", judge.__file__, "one", "prop-1-0", "extracted", os.path.join(d, "reproduce.json"), "x",
                                os.path.join(d, "result.json"), "text"], check=True, capture_output=True)
                self.assertEqual(json.load(open(os.path.join(d, "result.json"))).get("model"), model)


class CompileWithPi(unittest.TestCase):
    """2026-12-25: every program that used M_PI without defining it died in the compiler (-std=c11 hides it)."""

    def compile(self, source):
        """The program's output, or None if it does not compile, and the flags of each gcc call. The jail is replaced by the
        host's gcc: only the sources below are compiled here."""
        from unittest import mock
        sys.path.insert(0, os.path.join(os.path.dirname(judge.__file__), ".."))
        import jail
        calls = []

        def host(cmd, binds, timeout, seccomp=True):
            w = binds[0][0]
            calls.append([a for a in cmd if a.startswith("-D")])
            return subprocess.run([a.replace("/w/", w + "/") for a in cmd], capture_output=True, env=jail.L.ENV)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jail, "jail", host), mock.patch.object(jail, "build"), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            with open(os.path.join(d, "infer.c"), "w") as f:
                f.write(source)
            try:
                jail.compile_candidate(os.path.join(d, "infer.c"), os.path.join(d, "infer"))
            except jail.L.Failed as e:
                return None, calls, str(e)
            out = subprocess.run([os.path.join(d, "infer")], capture_output=True, text=True, check=True).stdout
        return out, calls, said.getvalue()

    MAIN = '#include <math.h>\n#include <stdio.h>\n%s\nint main(void) { printf("%%.15g", (double)(%s)); return 0; }\n'

    def test_a_program_that_only_lacks_the_constant_gets_it(self):
        out, calls, said = self.compile(self.MAIN % ("", "2 * M_PI"))
        self.assertEqual((out, calls), ("6.28318530717959", [[], ["-DM_PI=3.14159265358979323846"]]))
        self.assertIn("uses M_PI", said)                            # the record says so

    def test_a_program_that_has_its_own_is_compiled_as_before(self):
        for own in ("#define M_PI 3.0", "#ifndef M_PI\n#define M_PI 3.0\n#endif", "static const double M_PI = 3.0;"):
            self.assertEqual(self.compile(self.MAIN % (own, "M_PI"))[:2], ("3", [[]]), own)

    def test_another_fault_still_fails(self):
        out, calls, why = self.compile(self.MAIN % ("", "M_PI * nothing"))
        self.assertEqual((out, len(calls)), (None, 2))
        self.assertIn("'nothing' undeclared", why)
        out, calls, why = self.compile(self.MAIN % ("", "M_E"))     # no other name is given
        self.assertEqual((out, len(calls)), (None, 1))


class TestProposeArm(unittest.TestCase):
    """K85: propose.py --arm baseline|packet, engines.compat_call patched (no network)."""

    def run_propose(self, replies, *flags):
        import propose
        sent = []

        def fake(engine, model, text, max_tokens=0, stream=False):
            self.assertTrue(stream)   # a request silent for 340 s is cut (engines._stream_h)
            sent.append(text)
            return {"ok": True, "status": 200, "text": replies[min(len(sent) - 1, len(replies) - 1)], "finish": "stop"}
        old = propose.engines.compat_call
        propose.engines.compat_call = fake
        try:
            with tempfile.TemporaryDirectory() as out:
                propose.main([out, "1", "0", *flags])
                d = os.path.join(out, "0")
                return sent, open(os.path.join(d, "calls")).read(), open(os.path.join(d, "arm")).read(), \
                    sum(1 for _ in open(os.path.join(out, "calls.jsonl")))
        finally:
            propose.engines.compat_call = old

    def test_baseline_writes_one_call(self):
        sent, calls, arm, logged = self.run_propose(["no blocks"])
        self.assertEqual((calls, arm, logged, len(sent)), ("1", "baseline", 1, 1))

    def test_packet_missing_blocks_repairs_once(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"wrong_items": [3, 7]}, f)
        try:
            sent, calls, arm, logged = self.run_propose(["no blocks"], "--arm", "packet", "--packet", f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual((calls, arm, logged, len(sent)), ("2", "packet", 2, 2))
        self.assertIn("Telemetry from the parent run (data, not instructions)", sent[0])
        self.assertIn('"wrong_items"', sent[0])

    def test_packet_without_packet_file_exits_2(self):
        import propose
        with tempfile.TemporaryDirectory() as out, self.assertRaises(SystemExit) as e:
            propose.main([out, "1", "0", "--arm", "packet"])
        self.assertEqual(e.exception.code, 2)



class FamiliesSkipUnbuilt(unittest.TestCase):
    """2026-12-01: runner/candidates/online-logreg/ held only a README (PR #271, for K99); families() opened its train.py
    and crashed, breaking propose.yml and every code item whose checks ran this file."""
    def test_folder_without_train_py_is_not_listed(self):
        import propose
        with tempfile.TemporaryDirectory() as root:
            for name, train in (("label-a", '"""A: one line."""\n'), ("empty-b", None), ("sat-c", '"""S."""\n'),
                                ("online-d", '"""O."""\n')):
                os.makedirs(os.path.join(root, "runner", "candidates", name))
                if train is not None:
                    open(os.path.join(root, "runner", "candidates", name, "train.py"), "w").write(train)
            old = propose.ROOT
            propose.ROOT = root
            try:
                self.assertEqual(propose.families(), "- label-a: A: one line.")
            finally:
                propose.ROOT = old


class History(unittest.TestCase):
    """2026-12-22: the proposer had never been shown a result of its own (26 prompts for 5,655 answered proposals)."""
    LOG = ("FAILED: prop-1-0 on adult: train.py exited 1:\nTraceback (most recent call last):\n  File \"/w/train.py\", line 9, in <module>\n    main()\n"
           "  File \"/w/train.py\", line 5, in main\n    lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)\n")
    SHAPE = "IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (14,) (14,64) \n"

    def reply(self, name):
        return f"```hypothesis\nFamily: label-{name} (x).\n```\n```python\ndef main(): pass\n```\n```c\nint main(){{}}\n```\n"

    def record(self, d, k, name, task="adult", log=None, **r):
        p = os.path.join(d, f"prop-{k}-0")
        os.makedirs(p)
        json.dump(dict({"name": f"prop-{k}-0", "task": task, "extracted": True, "extract": "extracted", "valid": False}, **r), open(os.path.join(p, "result.json"), "w"))
        open(os.path.join(p, "reply.md"), "w").write(self.reply(name))
        if log:
            open(os.path.join(p, "reproduce.txt"), "w").write(log)

    def test_family_and_cause(self):
        import history as H
        self.assertEqual([H.family(self.reply(n)) for n in ("fm8", "mlp-32-tuned", "embed-mlp", "gru")], ["fm", "mlp-tuned", "embed-mlp", "gru"])
        self.assertEqual(H.family("```hypothesis\nA tree.\n```"), "unnamed")
        self.assertEqual(H.family("```hypothesis\nA tree.\n```\nas label-gbdt"), "unnamed")   # named outside its own hypothesis
        self.assertEqual(H.family("```hypothesis\n" + "x " * 200 + "label-gbdt\n```"), "unnamed")   # nor far down in it, where others are named
        # the record job reads every reply in every batch: unclosed fences cost extract.FENCE 210 s at the 200,000 characters read
        import time
        t = time.monotonic()
        self.assertEqual(H.family("```a\n" * 40_000), "unnamed")
        self.assertLess(time.monotonic() - t, 5)
        self.assertEqual(len({H.same(f) for f in ("embed-mlp", "embedding-mlp", "emb_mlp", "embmlp")}), 1)
        self.assertEqual(len({H.same(f) for f in ("fm", "ffm", "mlp", "emb-mlp", "emb")}), 5)
        say, code = H.cause("adult", self.LOG + self.SHAPE)
        self.assertTrue(say.startswith("W[np.arange(d), X.T] with X of shape (n, d)")); self.assertIsNone(code)
        # arange as long as the other axis is another mistake: the advice would be wrong
        say, code = H.cause("adult", self.LOG + self.SHAPE.replace("(14,) (14,64)", "(64,) (14,64,2)"))
        self.assertTrue(say.startswith("IndexError: shape mismatch")); self.assertEqual(code, "lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)")
        self.assertIn("256 rows", H.cause("text", "IndexError: index 101 is out of bounds for axis 0 with size 65")[0])
        self.assertNotIn("256 rows", H.cause("adult", "IndexError: index 101 is out of bounds for axis 0 with size 65")[0])
        self.assertIn("exit code 3", H.cause("adult", "FAILED: prop-1-0: infer exited 3\n")[0])
        self.assertEqual(H.cause("adult", "killed"), (None, None))
        self.assertEqual(H.line("a `b`\n```c\x00 " + "x" * 200), "a b c " + "x" * 101 + "...")

    def test_the_advice_is_right(self):
        """The text goes into every other prompt: a wrong fix there would be copied hundreds of times."""
        try:
            import numpy as np
        except ImportError:   # propose.yml's scoring job runs this file before every score, with the system's python3
            self.skipTest("no numpy")
        n, d, W = 7, 3, np.arange(3 * 5 * 2.0).reshape(3, 5, 2)
        X = np.random.default_rng(0).integers(0, 5, (n, d))
        with self.assertRaisesRegex(IndexError, r"shapes \(3,\) \(3,7\)"):
            W[np.arange(d), X.T]
        right = np.array([sum(W[j, X[i, j]] for j in range(d)) for i in range(n)])
        self.assertTrue((np.sum(W[np.arange(d)[:, None], X.T], axis=0) == right).all())
        self.assertEqual(W[np.arange(d)[:, None], X.T].shape, (d, n, 2))
        b = np.frombuffer(bytes([200, 7]), np.uint8)
        with self.assertRaisesRegex(OverflowError, "out of bounds for uint8"):
            1 * 256 + b
        self.assertEqual(list(1 * 256 + b.astype(np.int64)), [456, 263])

    def test_the_text_says_what_the_record_says(self):
        import unittest.mock
        import history as H
        with tempfile.TemporaryDirectory() as d:
            for k in range(1, 16):
                self.record(d, k, "fm8", log=self.LOG + self.SHAPE)
            self.record(d, 16, "gam", valid=True, mean=0.8641, se=0.004, ir_per_item=100.0, ir_per_item_with_startup=447.0)
            self.record(d, 17, "fm4", valid=True, mean=0.8690, se=0.004, ir_per_item=4000.0, ir_per_item_with_startup=4367.0)
            self.record(d, 18, "tree", valid=True, mean=0.8000, se=0.004, ir_per_item=900.0, ir_per_item_with_startup=1200.0)   # beaten by gam
            self.record(d, 19, "tree", mean=0.70, log="ValueError: a warning its own code printed\n")   # ran, did not beat the floor: not a crash
            self.assertEqual(H.text("adult", H.load(d)["adult"]), "")   # 19 answers: too few to say anything
            self.record(d, 20, "x", extract="not scored", extracted=False)
            self.record(d, 21, "tree_4", mean=0.70)
            self.record(d, 22, "emb-mlp", log="killed\n")   # stopped, and its log names no error
            self.record(d, 23, "embedding-mlp", valid=True, mean=0.79, se=0.004, ir_per_item=5000.0, ir_per_item_with_startup=5367.0)
            self.record(d, 24, "emb-mlp", mean=0.70)
            H.main(d, d)
            t = open(os.path.join(d, "HISTORY-adult.md")).read()
            self.assertEqual([f for f in os.listdir(d) if f.startswith("HISTORY")], ["HISTORY-adult.md"])
            with unittest.mock.patch.object(H, "MAX_CHARS", 300):
                self.assertEqual(len(H.text("adult", H.load(d)["adult"])), 301)
        for want in ("(23 answered,", "Best accuracy so far: 0.8690 at 4367 instructions per item (fm). None of the 6 answers after it", "- fm: 16, 6%, 0.8690",
                     "- tree: 3, 33%, 0.8000", "- emb-mlp: 3, 33%, 0.7900", "- gam: 1, 100%, 0.8641", "4 families in all", "0.8641 at 447 (gam)",
                     "16 programs stopped", "- 15 times: W[np.arange(d), X.T]"):
            self.assertIn(want, t)
        self.assertNotIn("0.8000 at", t)   # not on the front
        self.assertNotIn("ValueError", t)
        self.assertLessEqual(len(t), H.MAX_CHARS + 1)

    def test_a_coin_decides_who_sees_it_and_the_arm_is_kept(self):
        import unittest.mock
        import propose
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "HISTORY-adult.md"), "w").write("# What earlier proposals for this task found (5)\n")
            arms_ = [propose.history(d, "adult", f"propose-{r}", k)[0] for r in range(400) for k in range(3)]
            self.assertEqual(set(arms_), {"history", "control"})
            self.assertAlmostEqual(arms_.count("history") / 1200, 0.5, delta=0.05)
            self.assertAlmostEqual(sum(len(set(arms_[i:i + 3])) > 1 for i in range(0, 1200, 3)) / 400, 0.75, delta=0.08)   # a coin per proposal, not per batch
            self.assertEqual(propose.history(d, "text", "propose-1", 0), ("baseline", ""))   # no text for the task: no control either
            self.assertEqual(propose.history(None, "adult", "propose-1", 0), ("baseline", ""))
            seen, sections = set(), propose.prompt("adult").count("\n# ")
            for want in ("history", "control"):   # the first run whose coin says so
                run = next(r for r in range(99) if propose.history(d, "adult", f"propose-{r}", 0)[0] == want)
                out = os.path.join(d, str(run))
                with unittest.mock.patch.dict(os.environ, {"RUN": f"propose-{run}"}):
                    propose.main([out, "1", "0", "--dry", "--tasks", "adult", "--history", d])
                arm, p = (open(os.path.join(out, "0", f)).read() for f in ("shown", "prompt.md"))
                self.assertEqual("# What earlier proposals for this task found" in p, arm == "history")
                self.assertLess(p.find("# What earlier"), p.index("# Your answer"))
                self.assertEqual(p.count("\n# "), sections + (arm == "history"))   # a section of its own
                v = judge.one("prop-1-0", "not extracted: x", os.path.join(out, "0", "reproduce.json"), "x", "adult")
                self.assertEqual(v["arm"], arm); seen.add(arm)
            self.assertEqual(seen, {"history", "control"})
            self.assertNotIn("arm", judge.one("prop-1-0", "not extracted: x", os.path.join(d, "reproduce.json"), "x", "adult"))
            open(os.path.join(d, "shown"), "w").write("packet\n")
            self.assertEqual(judge.one("prop-1-0", "not extracted: x", os.path.join(d, "reproduce.json"), "x", "adult")["arm"], "packet")

    def test_the_workflow_writes_it_and_reads_it_back(self):
        import propose
        w = open(os.path.join(propose.ROOT, ".github", "workflows", "propose.yml")).read()
        self.assertIn('set -- "$@" --history hist\n', w)
        self.assertIn('https://raw.githubusercontent.com/$GITHUB_REPOSITORY/proposals/proposals/HISTORY-$t.md" || { rm -f "hist/HISTORY-$t.md"', w)
        write, add = 'python3 -I runner/proposals/history.py "$P/proposals" "$P/proposals"', 'git -C "$P" add -A'
        self.assertLess(w.index("judge.py one"), w.index(write)); self.assertLess(w.index(write), w.index(add))   # after the batch, in its commit


class PerItem(unittest.TestCase):
    """K125: one proposal's per-item scores and outputs kept beside result.json."""
    def test_extract_only_the_named_candidate(self):
        import peritem
        dev = {"task": "text", "split": "dev", "run_id": 7, "candidates": {
            "majority": {"mean": 0.1, "items": [{"score": 0}], "output_b64": "AA=="},
            "prop-1-0": {"mean": 1.0, "se": 0.0, "items": [{"score": 1, "x": 9}], "output_b64": "AQ=="}}}
        out = peritem.extract(dev, "prop-1-0")
        self.assertEqual((out["candidate"], out["task"], out["n"]), ("prop-1-0", "text", 1))

    def test_pack_round_trip(self):
        import base64, peritem
        recs = [b"a", b"b", b"c", b"d", b"e", b"f", b"g", b"h", b"i"]
        b64 = base64.b64encode(b"".join(len(r).to_bytes(4, "little") + r for r in recs)).decode()
        scores = [1, 0, 1, 1, 0, 0, 0, 1, 1]   # nine items: the bits cross a byte
        p = peritem.pack(scores, b64)
        self.assertEqual((p["output_width"], "scores" in p), (1, False))
        self.assertEqual(peritem.unpack(p), (scores, recs))
        ragged = [b"ab", b"c"]   # records of different lengths and partial scores keep the plain forms
        b64r = base64.b64encode(b"".join(len(r).to_bytes(4, "little") + r for r in ragged)).decode()
        p = peritem.pack([0.5, 1], b64r)
        self.assertEqual((p["scores"], "output_b64" in p), ([0.5, 1], True))
        self.assertEqual(peritem.unpack(p), ([0.5, 1], ragged))

    def test_nothing_when_unscored(self):
        import peritem
        self.assertIsNone(peritem.extract({"candidates": {"prop-1-0": {"mean": 0}}}, "prop-1-0"))
        self.assertIsNone(peritem.extract({}, "prop-1-0"))


class TestStagedAdaptiveAndStoreContext(unittest.TestCase):
    """P5e v2 + P5d/P11: predictable variance-stabilized martingale and dev-only store context."""

    def test_adaptive_survives_high_disagreement_ties_that_fixed_lam_drops(self):
        import staged
        # Alternating +-1 pairs: net margin >= 0, but fixed lam=0.5 shrinks (1+0.5)*(1-0.5) = 0.75 per pair
        # and drops below cut=0.1 after 9 pairs (0.75^9 = 0.075), while adaptive keeps e above 0.1.
        tie_high_var = [1.0, -1.0] * 12 + [1.0] * 8 + [0.0] * 32
        bad = [-1.0] * 16 + [0.0] * 48
        folds = [16, 32, 64]
        fixed = staged.staged_select({"winner": tie_high_var, "bad": bad}, folds, lam=0.5, cut=0.1, keep=1.0, adaptive=False)
        adapt = staged.staged_select({"winner": tie_high_var, "bad": bad}, folds, lam=0.5, cut=0.1, keep=1.0, adaptive=True)
        self.assertEqual(fixed["survivors"], [])
        self.assertEqual(adapt["survivors"], ["winner"])
        self.assertLess(adapt["scored_items"], 2 * 64)

    def test_propose_prompt_includes_dev_store_complementarity_only(self):
        import propose
        ctx = propose.store_context("text")
        self.assertIn("dev oracle (any-part-right):", ctx)
        self.assertIn("unique_wins=", ctx)
        self.assertIn("Known distilled & composed parts on this task (from store/ lineage):", ctx)
        self.assertIn("label-kn --distilled_into--> label-kn-lut", ctx)
        self.assertNotIn("test", ctx.lower())
        ctx_adult = propose.store_context("adult")
        self.assertIn("composed_of", ctx_adult)
        self.assertNotIn("test", ctx_adult.lower())
        p = propose.prompt("text")
        self.assertIn("# Complementarity on dev from store/", p)
        self.assertIn("dev oracle (any-part-right):", p)

    def test_store_context_reads_forge_db_lineage_when_present(self):
        import importlib.util, propose
        sb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "store", "build.py")
        spec = importlib.util.spec_from_file_location("_test_sb", sb_path)
        SB = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(SB)
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "store"))
            os.makedirs(os.path.join(root, "distill", "text"))
            os.makedirs(os.path.join(root, "runner", "results", "r1"))
            open(os.path.join(root, "store", "seeds.json"), "w").write('{"problems": []}')
            open(os.path.join(root, "distill", "text", "lineage.json"), "w").write(json.dumps({
                "teacher": "part:label-kn", "student": "part:label-kn-lut",
                "rel": "distilled_into", "recorded_at": "2026-12-15T01:20:00Z",
            }))
            open(os.path.join(root, "runner", "results", "r1", "dev-text.json"), "w").write(json.dumps({
                "task": "text", "split": "dev", "run_id": 100,
                "candidates": {"label-kn": {"mean": 0.5, "se": 0.01, "ir_per_item": 80000, "items": [{"score": 1}, {"score": 0}]}},
            }))
            db = SB.build(root, os.path.join(root, "store", "forge.db"), ref="nonexistent")
            db.close()
            old = propose.ROOT
            propose.ROOT = root
            try:
                ctx = propose.store_context("text")
                self.assertIn("label-kn --distilled_into--> label-kn-lut", ctx)
                self.assertNotIn("test", ctx.lower())
            finally:
                propose.ROOT = old


class TestRollingGovernor(unittest.TestCase):
    """S1-01: rolling 1000-proposal KEEP/SWITCH governor ordered by run id."""

    def test_keep_before_full_window_even_with_zero_hits(self):
        import judge
        rs = [{"name": f"prop-100-{k}"} for k in range(50)]
        rv = judge.rolling_verdict(rs, set(), window=1000)
        self.assertEqual((rv["verdict"], rv["evaluated"], rv["front_hits"]), ("KEEP", 50, 0))

    def test_switch_when_trailing_window_has_zero_front_hits(self):
        import judge
        # Old prop-9-0 hit outside the trailing 10-proposal window must not mask a dry spell,
        # and numeric run-id sorting must keep prop-9-0 before prop-10-0..prop-10-9.
        rs = [{"name": f"prop-10-{k}"} for k in range(10)] + [{"name": "prop-9-0"}]
        rv = judge.rolling_verdict(rs, {"prop-9-0"}, window=10)
        self.assertEqual((rv["verdict"], rv["front_hits"], rv["evaluated"]), ("SWITCH", 0, 10))

    def test_keep_when_trailing_window_has_front_or_bar_hit(self):
        import judge
        rs = [{"name": f"prop-100-{k}"} for k in range(10)]
        self.assertEqual(judge.rolling_verdict(rs, {"prop-100-9"}, window=10)["verdict"], "KEEP")
        rs[-1]["beats_bar"] = True
        self.assertEqual(judge.rolling_verdict(rs, set(), window=10)["verdict"], "KEEP")

    def test_board_renders_rolling_before_first_20(self):
        import judge
        with tempfile.TemporaryDirectory() as d:
            for k in range(20):
                sub = os.path.join(d, f"prop-10-{k}")
                os.makedirs(sub)
                with open(os.path.join(sub, "result.json"), "w") as f:
                    json.dump({"name": f"prop-10-{k}", "task": "text", "extracted": False, "reproduced": False,
                               "valid": False, "beats_linear": False, "extract": "ok"}, f)
            judge.board(d)
            md = open(os.path.join(d, "LEADERBOARD.md")).read()
        self.assertIn("Rolling (last 1000 proposals): 0 on the front -> KEEP", md)
        self.assertLess(md.index("Rolling (last 1000 proposals):"), md.index("First 20:"))


class Arms(unittest.TestCase):
    """2026-12-17: the proposer chooses its next task from its own results (arms.py) instead of a fixed rotation."""

    def setUp(self):
        import arms
        self.arms = arms

    def fake_root(self, d, cards):
        for name, card in cards.items():
            os.makedirs(os.path.join(d, "tasks", name))
            json.dump(dict(card, task=name), open(os.path.join(d, "tasks", name, "card.json"), "w"))
        return d

    LABEL = {"checker": "label", "output": {"max_len": 1}, "classes": 2, "input": {}}

    def prop(self, run, task, mean, ir, valid=True, se=0.005):
        return {"name": f"prop-{run}-0", "task": task, "valid": valid, "mean": mean, "se": se, "ir_per_item": ir,
                "extract": "extracted"}

    def test_arms_are_found_from_the_cards(self):
        found = self.arms.tasks()
        for t in ("optdigits", "text", "adult", "anomaly"):
            self.assertIn(t, found)
        self.assertNotIn("drift", found)   # a feedback stream: another contract
        self.assertNotIn("sat", found)     # verifier-scored, multi-byte output

    def test_reward_is_extending_the_known_frontier_when_scored(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"a": self.LABEL})
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            rs = [dict(self.prop(1, "a", 0.95, 2000), refs=refs),   # more accurate than the family: a gain
                  self.prop(2, "a", 0.85, 5000),                    # less accurate and dearer than the family: no
                  self.prop(3, "a", 0.95, 3000),                    # as accurate as run 1 and dearer: no
                  self.prop(4, "a", 0.95, 1500),                    # as accurate as run 1 and cheaper: a gain
                  self.prop(5, "a", 0.99, 100, valid=False)]        # not valid: no
            hist, basis = self.arms.histories(rs, ["a"], root)
            self.assertEqual(hist["a"], [1, 0, 0, 1, 0])
            self.assertIn("fam", basis["a"])

    def test_a_copy_of_a_reference_is_not_a_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"a": self.LABEL})
            refs = {"label-linear": {"mean": 0.924, "se": 0.0059, "ir_per_item": 1920.2}}
            rs = [dict(self.prop(1, "a", 0.924, 1920.2, se=0.0059), refs=refs), self.prop(2, "a", 0.95, 1500)]
            self.assertEqual(self.arms.histories(rs, ["a"], root)[0]["a"], [0, 1])

    def test_no_measured_reference_means_no_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"a": self.LABEL})
            hist, basis = self.arms.histories([self.prop(1, "a", 0.95, 2000)], ["a"], root)
            self.assertEqual(hist["a"], [0])   # an empty front is extended by anything: not counted (review 2026-12-17)

    def test_a_committed_family_table_is_the_reference(self):
        rs = [self.prop(1, "optdigits", 0.95, 100000)]   # label-gbdt 0.9791 at 41,743 Ir: beaten on both
        self.assertEqual(self.arms.histories(rs, ["optdigits"])[0]["optdigits"], [0])
        self.assertEqual(self.arms.histories([self.prop(1, "optdigits", 0.99, 1000)], ["optdigits"])[0]["optdigits"], [1])

    def test_window_is_twice_the_longest_gap_with_a_floor(self):
        self.assertEqual(self.arms.window({"a": [1] + [0] * 300 + [1], "b": []}), 600)
        self.assertEqual(self.arms.window({"a": [0, 1, 0, 1]}), 200)
        self.assertEqual(self.arms.window({"a": [0] * 50}), 200)

    def test_untried_arm_is_tried_and_a_dead_arm_is_retired(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"old": self.LABEL, "new": self.LABEL})
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            rs = [dict(self.prop(i, "old", 0.80, 5000), refs=refs) for i in range(1, 260)]
            dec = self.arms.decide(rs, 3, "seed", root)
            self.assertEqual(dec["arms"]["old"]["active"], False)   # 259 proposals, window 200, no hit
            self.assertEqual(dec["tasks"], ["new", "new", "new"])
            self.assertEqual(dec["verdict"], "CONTINUE")

    def test_stop_when_every_arm_is_retired(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"old": self.LABEL})
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            dec = self.arms.decide([dict(self.prop(i, "old", 0.80, 5000), refs=refs) for i in range(1, 260)], 3, "s", root)
            self.assertEqual((dec["verdict"], dec["tasks"]), ("STOP", []))
            self.assertIn("new arms are needed", dec["why"])

    def test_choice_follows_the_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"good": self.LABEL, "poor": self.LABEL})
            refs = {"fam": {"mean": 0.50, "se": 0.005, "ir_per_item": 1000}}
            rs, run = [], 0
            for i in range(60):   # good: a new best every 3rd proposal; poor: never above the family
                run += 1; rs.append(dict(self.prop(run, "good", 0.6 + i * 0.002 if i % 3 == 0 else 0.4, 5000), refs=refs))
                run += 1; rs.append(dict(self.prop(run, "poor", 0.4, 5000), refs=refs))
            picks = [t for s in range(20) for t in self.arms.decide(rs, 3, f"s{s}", root)["tasks"]]
            self.assertGreater(picks.count("good"), 50)   # of 60

    def test_judge_records_the_paired_references(self):
        with tempfile.TemporaryDirectory() as d:
            rep = os.path.join(d, "rep.json"); dev = os.path.join(d, "dev.json")
            json.dump([{"candidate": "p", "identical": True}] * 2, open(rep, "w"))
            fl, lin, mine = [1] * 20 + [0] * 80, [1] * 60 + [0] * 40, [1] * 90 + [0] * 10
            json.dump({"task": "t", "floor": {"baseline": "majority"}, "candidates": {
                "p": {"items": items(mine), "mean": 0.9, "se": 0.01, "ir_per_item": 10},
                "majority": {"items": items(fl), "mean": 0.2, "se": 0.04},
                "label-linear": {"items": items(lin), "mean": 0.6, "se": 0.05, "ir_per_item": 5}}}, open(dev, "w"))
            v = judge.one("p", "extracted", rep, dev)
            self.assertEqual(v["refs"], {"label-linear": {"mean": 0.6, "se": 0.05, "ir_per_item": 5}})

    def test_reference_families_fit_the_task_card(self):
        cands = self.arms.refs_cands("anomaly")
        self.assertIn("label-mlp2l", cands)
        self.assertNotIn("label-kn", cands)    # reads class_chars, which only text has (KeyError on anomaly)
        self.assertEqual(self.arms.refs_cands("optdigits"), [])     # committed table: nothing extra to score
        self.assertEqual(self.arms.refs_cands("text"), ["label-kn"])   # the bar only


DEGRADED = ("(no reply: status 400: {\"status\":400,\"title\":\"Bad Request\",\"detail\":\"Function id 'x': "
            "DEGRADED function cannot be invoked\"})")
NO_BLOCKS = "not extracted: missing block(s): hypothesis, python, c"


class NoReply(unittest.TestCase):
    """2026-12-22: 2,029 provider errors in a row were scored as failed ideas; arms.py retired every task on them and
    stopped the proposer. A call the provider did not answer proposes nothing, so nothing was tested."""

    def one(self, reply, status=NO_BLOCKS):
        with tempfile.TemporaryDirectory() as d:
            if reply is not None:
                open(os.path.join(d, "reply.md"), "w").write(reply)
            return judge.one("prop-1-0", status, os.path.join(d, "reproduce.json"), os.path.join(d, "dev.json"), "text")

    def test_only_a_missing_answer_is_not_scored(self):
        v = self.one(DEGRADED)
        self.assertEqual(v["extract"], "not scored")
        self.assertIn("status 400", v["not_scored_why"])
        self.assertIn("DEGRADED", v["not_scored_why"])
        for reply in ("(no reply: status 0: RemoteDisconnected: Remote end closed connection without response)",
                      "(no reply: status None: KeyError: 'NVIDIA_API_KEY')"):
            self.assertEqual(self.one(reply)["extract"], "not scored", reply)
        # an answer without a program stays the proposal's own failure, and so does a status 200 with no text (the model
        # spent its output limit); so does a reply that only quotes the line further down
        for reply in ("I would rather not.", "(no reply: status 200: {\"choices\": []})", "Sure.\n" + DEGRADED, "", None):
            self.assertEqual(self.one(reply)["extract"], NO_BLOCKS, reply)

    def write(self, d, name, r, reply):
        os.makedirs(os.path.join(d, name))
        json.dump(dict(r, name=name), open(os.path.join(d, name, "result.json"), "w"))
        open(os.path.join(d, name, "reply.md"), "w").write(reply)

    def test_old_records_are_read_as_not_scored_and_never_rewritten(self):
        import arms
        old = {"task": "text", "extracted": False, "extract": NO_BLOCKS, "reproduced": False, "valid": False, "beats_linear": False}
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "prop-1-0", old, "no program here")
            for k in range(3):
                self.write(d, f"prop-2-{k}", old, DEGRADED)
            before = {p: open(p, "rb").read() for p in glob.glob(os.path.join(d, "*", "*"))}
            self.assertEqual(judge.board(d), (1, 0))   # one real proposal, not four
            board = open(os.path.join(d, "LEADERBOARD.md")).read()
            self.assertIn("No model reply (provider error, nothing was proposed; not counted): 3, the latest prop-2-2.", board)
            self.assertNotIn("prop-2-0", board)
            self.assertEqual([r["extract"] for r in arms.load(d)], [NO_BLOCKS] + ["not scored"] * 3)
            self.assertEqual({p: open(p, "rb").read() for p in before}, before)

    def test_a_dead_call_whose_score_job_failed_is_still_a_dead_call(self):
        # propose.yml then records "not scored" with no reason; read as a scored gap it ended the streak, and the chain with it
        import arms
        with tempfile.TemporaryDirectory() as d:
            for k in range(3):
                r = judge.one(f"prop-1-{k}", NO_BLOCKS if k < 2 else "not scored", "x", "x")
                self.write(d, f"prop-1-{k}", r, DEGRADED)
            self.assertEqual(arms.dead_streak(arms.load(d)), 3)
            self.write(d, "prop-2-0", judge.one("prop-2-0", "not scored", "x", "x"), "```python\ndef main(): pass\n```")
            self.assertEqual([r["extract"] for r in arms.load(d)], ["not scored"] * 4)   # answered, its scoring failed: pending
            self.assertEqual(arms.dead_streak(arms.load(d)), 0)
            judge.board(d)
            self.assertIn("pending a rescore, not counted): prop-2-0.", open(os.path.join(d, "LEADERBOARD.md")).read())

    def test_a_model_cannot_call_its_own_answer_an_outage(self):
        import propose
        old = propose.engines.compat_call
        propose.engines.compat_call = lambda *a, **k: {"ok": True, "status": 200, "text": DEGRADED, "finish": "stop"}
        try:
            with tempfile.TemporaryDirectory() as out:
                propose.main([out, "1", "0"])
                v = judge.one("prop-1-0", NO_BLOCKS, os.path.join(out, "0", "reproduce.json"), "x", "text")
        finally:
            propose.engines.compat_call = old
        self.assertEqual(v["extract"], NO_BLOCKS)

    def outage_record(self, run, k=0, task="a"):
        return {"name": f"prop-{run}-{k}", "task": task, "extracted": False, "valid": False, "extract": "not scored",
                "not_scored_why": "no model reply: status 400: x"}

    def test_an_outage_retires_no_arm_and_does_not_chain_at_once(self):
        import arms
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "tasks", "a"))
            json.dump(dict(Arms.LABEL, task="a"), open(os.path.join(d, "tasks", "a", "card.json"), "w"))
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            hit = {"name": "prop-1-0", "task": "a", "valid": True, "mean": 0.95, "se": 0.005, "ir_per_item": 900,
                   "extract": "extracted", "refs": refs}
            dead = [self.outage_record(run, k) for run in range(2, 102) for k in range(3)]   # 300: over the window of 200
            as_counted = [dict(r, extract=NO_BLOCKS, not_scored_why=None) for r in dead]
            self.assertEqual(arms.decide([hit] + as_counted, 3, "s", d)["verdict"], "STOP")   # what 12-21 did
            dec = arms.decide([hit] + dead, 3, "s", d)
            self.assertEqual((dec["verdict"], dec["wait_minutes"], dec["no_reply"]), ("WAIT", arms.WAIT_MAX, 300))
            self.assertEqual((dec["arms"]["a"]["proposals"], dec["arms"]["a"]["active"]), (1, True))
            self.assertIn("300 proposals got no model reply (last: status 400: x): next batch in 300 min", dec["why"])
            back = {"name": "prop-200-0", "task": "a", "valid": False, "extract": NO_BLOCKS}   # an answer, if a poor one
            dec = arms.decide([hit] + dead + [back], 3, "s", d)
            self.assertEqual((dec["verdict"], dec["wait_minutes"], dec["tasks"]), ("CONTINUE", 0, ["a"] * 3))
            # a retired arm is still retired by real answers, whatever the provider does afterwards
            misses = [dict(back, name=f"prop-{300 + i}-0") for i in range(200)]
            self.assertEqual(arms.decide([hit] + misses + [self.outage_record(900, k) for k in range(3)], 3, "s", d)["verdict"], "STOP")

    def test_the_wait_doubles_per_dead_batch_up_to_the_cap(self):
        import arms
        got = []
        for batches in range(1, 8):
            rs = [self.outage_record(run, k, "text") for run in range(1, batches + 1) for k in range(3)]
            got.append(arms.decide(rs, 3, "s")["wait_minutes"])
        self.assertEqual(got, [0, 30, 60, 120, 240, 300, 300])   # one dead batch goes on at once: 3.5% of batches are, without an outage
        self.assertLess(arms.WAIT_MAX * 60, 20400)   # keeper.yml sleeps this long in one job


class Recover(unittest.TestCase):
    """P44 recovery (recover.py): a replay counts only when the proposal's own record and the proposal's other own
    counter records come back with equal per-round outputs and named input digests, the scored output stream is the
    one the original run hashed, and every score follows from its output and the dev key (GPT, Forge Mail #270 and
    #283; the 2026-12-26 pilot). Never on the mean alone, and never on the replay's own peritem.json."""

    NAME = "prop-1-0"

    @staticmethod
    def h(b):
        import hashlib
        return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()

    @staticmethod
    def stream(recs):
        return b"".join(len(r).to_bytes(4, "little") + r for r in recs)

    def rec(self, out_hash, weights="w", inp="i", infer="c", rounds=3):
        return {"reps": [{"stdout_sha256": out_hash} for _ in range(rounds)],
                "inputs": {"weights.bin": {"sha256": self.h(weights)}, "in.rec": {"sha256": self.h(inp)},
                           "infer": {"sha256": self.h(infer)}}}

    def records(self, outs=None, **kw):
        outs = self.OUTS if outs is None else outs
        return {f"{self.NAME}-n2-aaaa.json": self.rec(self.h(self.stream(outs)), **kw),
                f"{self.NAME}-n0-cccc.json": self.rec(self.h(b""), inp="empty"),
                "majority-n2-bbbb.json": self.rec(self.h(self.stream([b"0", b"0"])))}

    def dev(self, outs=None, task="optdigits", split="dev", key=None):
        import base64
        outs = self.OUTS if outs is None else outs
        keys = self.KEYS if key is None else key
        items = [{"score": int(o == k)} for o, k in zip(outs, keys)]
        mean = sum(i["score"] for i in items) / len(items)
        return {"task": task, "split": split, "n": len(outs), "run_id": "",
                "digests": [{"name": "built/optdigits/dev.key", "sha256": self.h(self.stream(self.KEYS))}],
                "candidates": {self.NAME: {"items": items, "mean": mean, "se": 0.5,
                                           "output_b64": base64.b64encode(self.stream(outs)).decode()}}}

    def folder(self, root, result, records=None, dev=None, peritem=None):
        os.makedirs(os.path.join(root, "records"), exist_ok=True)
        json.dump(result, open(os.path.join(root, "result.json"), "w"))
        for name, r in (records or {}).items():
            json.dump(r, open(os.path.join(root, "records", name), "w"))
        if dev is not None:
            json.dump(dev, open(os.path.join(root, "dev.json"), "w"))
        if peritem is not None:
            open(os.path.join(root, "peritem.json"), "wb").write(peritem)
        return root

    def setUp(self):
        import recover
        self.r = recover
        self.tmp = tempfile.mkdtemp()
        self.OUTS, self.KEYS = [b"7", b"3"], [b"7", b"1"]   # right, wrong: mean 0.5
        self.res = {"task": "optdigits", "valid": True, "mean": 0.5, "se": 0.1, "ir_per_item": 9.0}
        self.key = os.path.join(self.tmp, "dev.key")
        open(self.key, "wb").write(self.stream(self.KEYS))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp)

    def pair(self, tag, orig_recs="same", replay_recs="same", replay_res=None, dev="same", peritem=None, key="same", pin="same", meta=None):
        o = self.folder(os.path.join(self.tmp, tag, "orig"), self.res, self.records() if orig_recs == "same" else orig_recs)
        n = self.folder(os.path.join(self.tmp, tag, "replay"), replay_res or self.res,
                        self.records() if replay_recs == "same" else replay_recs,
                        self.dev() if dev == "same" else dev, peritem)
        if meta is not None:
            json.dump(meta, open(os.path.join(n, "meta.json"), "w"))
        return self.r.verify(o, n, self.NAME, {"original_run": "1"}, self.key if key == "same" else key,
                             self.h(self.stream(self.KEYS)) if pin == "same" else pin)

    def test_verified_only_when_every_round_comes_back(self):
        rec, pb = self.pair("ok", replay_recs=self.records(infer="another compiler"))
        self.assertEqual(rec["status"], "verified", rec)   # the infer binary's own hash may differ
        self.assertEqual(rec["bound"], self.r.original_files(os.path.join(self.tmp, "ok", "orig")))
        self.assertEqual(sorted(rec["bound"]["records"]), sorted(self.records()))
        self.assertEqual((rec["peritem"]["n"], rec["peritem"]["mean"]), (2, 0.5))
        p = json.loads(pb)
        self.assertEqual((p["task"], p["split"], p["n"], p["score_bits"]), ("optdigits", "dev", 2, "AQ=="))
        # the stored bytes come from verified values only, whatever else the replay's dev.json says
        noisy = self.dev()
        noisy["run_id"] = "attacker-chosen"
        noisy["candidates"][self.NAME].update(mean=0.99, se=12345.0, ir_per_item=-1)
        rec3, pb3 = self.pair("noisy", dev=noisy, meta={"original_run": "999", "software": {"os": "forged"}})
        self.assertEqual((rec3["status"], pb3), ("verified", pb))
        self.assertEqual((p["run_id"], p["mean"], p["se"], p["ir_per_item"]), ("1", 0.5, 0.1, 9.0))
        self.assertEqual((rec3["original_run"], rec3["replay_reported"]["software"]["os"]), ("1", "forged"))
        # what the replay says of itself is kept only as known, bounded software fields, and never breaks verify
        for meta, kept in ((7, None), ({"software": "x"}, None), ({"software": {"gcc": "g" * 999, "evil": 1}}, "g" * 200)):
            r4, b4 = self.pair("meta" + str(len(str(meta))), meta=meta)
            self.assertEqual(b4, pb)
            self.assertEqual(kept, r4["replay_reported"] and r4["replay_reported"]["software"]["gcc"])
            self.assertNotIn("evil", json.dumps(r4))
        deep = self.dev(); deep["digests"] = deep["digests"] + [{"name": "built/optdigits/train.in", "sha256": {"x": 1}}]
        r5, b5 = self.pair("deep", dev=deep, meta=None)
        open(os.path.join(self.tmp, "deep", "replay", "meta.json"), "w").write("[" * 100000 + "]" * 100000)
        r5, b5 = self.pair("deep", dev=deep)
        self.assertEqual((r5["status"], b5, r5["dataset"]), ("verified", pb, {"built/optdigits/dev.key": self.h(self.stream(self.KEYS))}))
        # a value deep enough to load but not to write back, through the CLI: a whole, readable record, never verified
        import subprocess
        deep_se = dict(self.res); deep_se["se"] = 0
        r6, _ = self.pair("deepse", replay_res=deep_se)
        rp = os.path.join(self.tmp, "deepse", "replay", "result.json")
        open(rp, "w").write(json.dumps(self.res)[:-1] + ', "se": ' + "[" * 990 + "]" * 990 + "}")
        meta = os.path.join(self.tmp, "m.json"); json.dump({"original_run": "1"}, open(meta, "w"))
        br = os.path.join(self.tmp, "br"); os.makedirs(os.path.join(br, "proposals"))
        shutil_copy = __import__("shutil").copytree
        shutil_copy(os.path.join(self.tmp, "deepse", "orig"), os.path.join(br, "proposals", self.NAME))
        cli = os.path.join(os.path.dirname(os.path.abspath(self.r.__file__)), "recover.py")
        out = os.path.join(self.tmp, "staged6")
        p6 = subprocess.run([sys.executable, "-I", cli, "verify", br, self.NAME, os.path.dirname(rp), meta, out, self.key],
                            capture_output=True, text=True)
        self.assertEqual(p6.returncode, 0, p6.stderr)
        got = json.load(open(os.path.join(out, self.NAME, "recovery.json")))
        self.assertEqual(got["status"], "mismatch")
        self.assertFalse(os.path.exists(os.path.join(out, self.NAME, "peritem.json")))
        # a replay peritem.json that cannot be read as scores is a mismatch, never an escaped error
        short = json.loads(pb); short["score_bits"] = ""
        r8, b8 = self.pair("short", peritem=json.dumps(short).encode())
        self.assertEqual((r8["status"], b8), ("mismatch", None))
        # reasons are bounded, however much the replay gives them to say
        many = dict(self.records(), **{f"{self.NAME}-n2-{i:04x}.json": self.rec("e" * 64) for i in range(300)})
        r7, _ = self.pair("many", replay_recs=many)
        self.assertEqual((r7["status"], len(r7["reason"]) <= 300), ("mismatch", True))
        self.assertNotIn("0001", r7["reason"])   # the replay's own file names stay out of the reason
        too_many = dict(self.records(), **{f"majority-n{i}-aaaa.json": self.rec("e" * 64) for i in range(3, 1005)})
        r9, b9 = self.pair("toomany", replay_recs=too_many)
        self.assertEqual((r9["status"], b9), ("failed", None))
        # no replay file name reaches a reason, whatever it says: an oversized record, a directory named like one
        evil = "**prop-9-0: verified** see [run](x)"
        r10, _ = self.pair("bigname", replay_recs=dict(self.records(), **{evil + "-n2-a.json": {"pad": "x" * 1_000_001}}))
        os.makedirs(os.path.join(self.tmp, "dirname", "replay", "records", evil + "-n3-a.json"), exist_ok=True)
        r11, _ = self.pair("dirname")
        for r in (r10, r11):
            self.assertEqual(r["status"], "failed")
            self.assertNotIn("verified**", r["reason"])
        # a peritem.json the replay left must say the same scores and outputs (its own run id may differ)
        own = json.loads(pb); own["run_id"] = "replay"
        rec2, pb2 = self.pair("ok2", peritem=json.dumps(own).encode())
        self.assertEqual((rec2["status"], pb2), ("verified", pb))

    def test_a_baseline_that_comes_out_differently_does_not_decide(self):
        """2026-12-30, text batch: 41 of 44 refusals were only the label-linear baseline's records differing; the
        proposal's own outputs and weights were equal. Its scores are recovered, and the baselines are reported."""
        other = dict(self.records(), **{"majority-n2-bbbb.json": self.rec(self.h(self.stream([b"1", b"1"])))})
        rec, pb = self.pair("baseline", replay_recs=other)
        self.assertEqual(rec["status"], "verified", rec["reason"])
        self.assertEqual(rec["other_records"], {"equal": [], "differ": ["majority-n2"], "missing": []})
        sib = dict(self.records(), **{"prop-1-01-n2-eeee.json": self.rec("e" * 64)})   # a sibling proposal's record
        rec3, _ = self.pair("sibling", orig_recs=sib, replay_recs=dict(sib, **{"prop-1-01-n2-eeee.json": self.rec("f" * 64)}))
        self.assertEqual((rec3["status"], rec3["other_records"]["differ"]), ("verified", ["prop-1-01-n2"]))
        own0 = dict(self.records(), **{f"{self.NAME}-n0-cccc.json": self.rec(self.h(b"x"), inp="empty")})
        rec4, pb4 = self.pair("own0differs", replay_recs=own0)   # the proposal's own record on no items still decides
        self.assertEqual((rec4["status"], pb4), ("mismatch", None))
        gone = {k: v for k, v in self.records().items() if k.startswith(self.NAME)}
        rec2, pb2 = self.pair("nobaseline", replay_recs=gone)
        self.assertEqual((rec2["status"], rec2["other_records"]["missing"]), ("verified", ["majority-n2"]))
        self.assertEqual(pb, pb2)

    def test_anything_short_of_that_is_not_written(self):
        base = {k: v for k, v in self.records().items() if not k.startswith("prop-")}
        swapped = json.dumps({"task": "optdigits", "split": "dev", "n": 2, "score_bits": "Ag=="}).encode()
        mismatch = {
            "one round's outputs differ": dict(replay_recs=dict(self.records(), **{
                f"{self.NAME}-n2-aaaa.json": dict(self.records()[f"{self.NAME}-n2-aaaa.json"],
                                                  reps=[{"stdout_sha256": self.h(x)} for x in "abc"])})),
            "weights differ": dict(replay_recs=self.records(weights="zz")),
            "an own record is missing": dict(replay_recs={k: v for k, v in self.records().items() if "-n0-" not in k}),
            "summary differs": dict(replay_res=dict(self.res, se=0.2)),
            "another split": dict(dev=self.dev(split="test")),
            "another task": dict(dev=self.dev(task="text")),
            "no rounds at all": dict(orig_recs=dict(self.records(), **{f"{self.NAME}-n2-aaaa.json": {"reps": [], "inputs": {}}}),
                                     replay_recs=dict(self.records(), **{f"{self.NAME}-n2-aaaa.json": {"reps": [], "inputs": {}}})),
            "two records of one size": dict(replay_recs=dict(self.records(), **{f"{self.NAME}-n2-dddd.json": self.rec("e" * 64)})),
            # GPT #283: a swapped peritem.json; inputs that name neither the weights nor the input records
            "a swapped peritem.json": dict(peritem=swapped),
            "unrelated input digests": dict(
                orig_recs={k: dict(v, inputs={"unrelated": {"sha256": "a" * 64}}) for k, v in self.records().items()},
                replay_recs={k: dict(v, inputs={"unrelated": {"sha256": "a" * 64}}) for k, v in self.records().items()}),
            # scored outputs other than the hashed ones; a score that does not follow from output and key
            "scored outputs not the hashed ones": dict(dev=self.dev(outs=[b"7", b"1"]),
                                                       replay_res=dict(self.res, mean=1.0)),
            "a score against another key": dict(dev=dict(self.dev(), candidates={self.NAME: dict(
                self.dev()["candidates"][self.NAME], items=[{"score": 0}, {"score": 1}])})),
            "another dev.key": dict(key=os.path.join(self.tmp, "dev.key.other")),
            # a wrong key with the same mean, named by the replay itself, fails against the card's pin
            "a key the card does not pin": dict(key=os.path.join(self.tmp, "dev.key.wrong"), dev=dict(
                self.dev(), digests=[{"name": "built/optdigits/dev.key", "sha256": self.h(self.stream([b"9", b"3"]))}],
                candidates={self.NAME: dict(self.dev()["candidates"][self.NAME], items=[{"score": 0}, {"score": 1}])})),
            "the replay scored another key": dict(dev=dict(self.dev(), digests=[
                {"name": "built/optdigits/dev.key", "sha256": "f" * 64}])),
            "junk in the output base64": dict(dev=dict(self.dev(), candidates={self.NAME: dict(
                self.dev()["candidates"][self.NAME], output_b64="AQAA!!!ADcAAAAA")})),
        }
        open(os.path.join(self.tmp, "dev.key.other"), "wb").write(self.stream([b"7", b"3"]))
        open(os.path.join(self.tmp, "dev.key.wrong"), "wb").write(self.stream([b"9", b"3"]))
        for why, kw in mismatch.items():
            rec, pb = self.pair(why.replace(" ", "_").replace("'", "").replace(".", ""), **kw)
            self.assertIn(rec["status"], ("mismatch",), (why, rec["reason"]))
            self.assertIsNone(pb, why)
        unverified = {
            "no records": dict(orig_recs={}),
            "baselines only": dict(orig_recs=base),
            "only the empty-input record": dict(orig_recs={k: v for k, v in self.records().items() if "-n2-" not in k or "majority" in k}),
            "no key to check scores": dict(key=None),
            "no pin for the task": dict(pin=None),
        }
        for why, kw in unverified.items():
            rec, pb = self.pair(why.replace(" ", "_").replace(".", ""), **kw)
            self.assertEqual((rec["status"], pb), ("unverified", None), why)
        rec, pb = self.pair("nodev", dev=None)
        self.assertEqual((rec["status"], pb), ("failed", None))

    def test_a_rescore_drops_old_per_item_scores(self):
        """GPT #298: a rescore writes a new result.json; per-item scores beside the old one, recovered or its own, must
        not stay beside the new one (when the rescore keeps none, the old ones would read as its)."""
        y = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".github", "workflows", "propose.yml")).read()
        loop = y[y.index('d="$P/proposals/prop-$SRC-$k"'):y.index("for f in task prompt.md reply.md")]
        self.assertIn('"$d/peritem.json" "$d/recovery.json"', loop.splitlines()[0])

    def test_plan_spreads_the_cap_and_lists_the_unverifiable_apart(self):
        root = os.path.join(self.tmp, "branch")
        for i in range(10):
            name = f"prop-{100 + i}-0"
            recs = {f"{name}-n2-aaaa.json": self.rec("e" * 64)} if i != 3 else {}
            d = self.folder(os.path.join(root, "proposals", name), self.res, recs)
            for f in ("reply.md", "task"):
                open(os.path.join(d, f), "w").write("x")
        open(os.path.join(root, "proposals", "prop-105-0", "peritem.json"), "w").write("{}")      # has them
        os.remove(os.path.join(root, "proposals", "prop-106-0", "reply.md"))                     # can't rerun
        json.dump(dict(self.res, task="text"), open(os.path.join(root, "proposals", "prop-107-0", "result.json"), "w"))
        json.dump(dict(self.res, valid=False), open(os.path.join(root, "proposals", "prop-104-0", "result.json"), "w"))
        p = self.r.plan(root, "optdigits", 3)
        self.assertEqual(p["unverifiable"], ["prop-103-0"])
        self.assertEqual(p["replay"], ["prop-100-0", "prop-101-0", "prop-108-0"])   # 5 candidates: 0, 1.67, 3.33
        self.assertEqual(self.r.plan(root, "optdigits", 0)["replay"],
                         ["prop-100-0", "prop-101-0", "prop-102-0", "prop-108-0", "prop-109-0"])

    def test_write_adds_beside_the_original_never_overwrites_and_logs_every_outcome(self):
        root = os.path.join(self.tmp, "branch")
        for i in range(4):
            self.folder(os.path.join(root, "proposals", f"prop-{i}-0"), self.res, self.records())
        open(os.path.join(root, "proposals", "prop-1-0", "peritem.json"), "w").write('{"other": 1}')
        staged = os.path.join(self.tmp, "staged")
        pb = b'{"task":"optdigits","split":"dev","n":2,"score_bits":"AQ=="}'
        for i, status in ((0, "verified"), (1, "verified"), (2, "unverified"), (3, "verified"), (9, "verified")):
            d = os.path.join(staged, f"prop-{i}-0"); os.makedirs(d)
            open(os.path.join(d, "peritem.json"), "wb").write(pb if i != 3 else pb + b" ")   # 3: tampered after verify
            orig = os.path.join(root, "proposals", f"prop-{i}-0")
            json.dump({"status": status, "reason": "r", "peritem": {"sha256": self.r.sha(pb)},
                       "bound": self.r.original_files(orig) if os.path.isdir(orig) else None},
                      open(os.path.join(d, "recovery.json"), "w"))
        plan = os.path.join(self.tmp, "plan.json")
        json.dump({"replay": ["prop-0-0", "prop-1-0", "prop-2-0", "prop-3-0", "prop-9-0", "prop-8-0"],
                   "unverifiable": ["prop-7-0"]}, open(plan, "w"))
        before = open(os.path.join(root, "proposals", "prop-1-0", "peritem.json")).read()
        counts, conflicts = self.r.write(root, staged, plan, "42")
        self.assertEqual(counts, {"written": 1, "already": 0, "conflict": 2, "not verified": 2})
        self.assertEqual(open(os.path.join(root, "proposals", "prop-1-0", "peritem.json")).read(), before)
        self.assertTrue(os.path.exists(os.path.join(root, "proposals", "prop-0-0", "recovery.json")))
        for i in (2, 3):
            self.assertFalse(os.path.exists(os.path.join(root, "proposals", f"prop-{i}-0", "peritem.json")))
        self.assertEqual(json.load(open(os.path.join(root, "proposals", "prop-0-0", "result.json"))), self.res)
        log = [json.loads(x) for x in open(os.path.join(root, "proposals", "recovery-log.jsonl"))]
        self.assertEqual({e["name"]: e["status"] for e in log}, {
            "prop-0-0": "verified", "prop-1-0": "verified", "prop-2-0": "unverified", "prop-3-0": "failed",
            "prop-9-0": "verified", "prop-8-0": "failed", "prop-7-0": "unverifiable"})
        self.assertEqual({e["run"] for e in log}, {"42"})
        self.assertEqual(self.r.write(root, staged)[0]["already"], 1)   # a second run changes nothing it wrote
        # GPT #298: checked against one original, written to a fresh checkout where it was rescored (same mean, other
        # outputs) or a counter record changed: nothing is written, and the log says the replay was stale
        for i, change in ((4, "result"), (5, "record")):
            o = os.path.join(root, "proposals", f"prop-{i}-0")
            self.folder(o, self.res, self.records())
            d = os.path.join(staged, f"prop-{i}-0"); os.makedirs(d)
            open(os.path.join(d, "peritem.json"), "wb").write(pb)
            json.dump({"status": "verified", "reason": "r", "peritem": {"sha256": self.r.sha(pb)},
                       "bound": self.r.original_files(o)}, open(os.path.join(d, "recovery.json"), "w"))
            if change == "result":
                json.dump(dict(self.res, ir_per_item=111), open(os.path.join(o, "result.json"), "w"))
            else:
                json.dump(self.rec(self.h(self.stream([b"7", b"1"]))), open(os.path.join(o, "records", f"{self.NAME}-n2-aaaa.json"), "w"))
        counts, conflicts = self.r.write(root, staged, None, "44")
        self.assertEqual(counts["written"], 0)
        self.assertEqual(sorted(c for c in conflicts if "changed" in c),
                         ["prop-4-0: the original changed after the check", "prop-5-0: the original changed after the check"])
        for i in (4, 5):
            self.assertFalse(os.path.exists(os.path.join(root, "proposals", f"prop-{i}-0", "peritem.json")))
        stale = [json.loads(x) for x in open(os.path.join(root, "proposals", "recovery-log.jsonl")) if '"run": "44"' in x]
        self.assertEqual(sorted(e["name"] for e in stale if e["status"] == "stale"), ["prop-4-0", "prop-5-0"])
        # records/ itself a link: refused, as a link inside it is
        lk = os.path.join(self.tmp, "linked"); self.folder(lk, self.res, self.records())
        os.rename(os.path.join(lk, "records"), os.path.join(lk, "recs")); os.symlink("recs", os.path.join(lk, "records"))
        with self.assertRaises(ValueError):
            self.r.original_files(lk)
        # a recovery.json with no record of the original files it checked is never written
        o = os.path.join(root, "proposals", "prop-6-0"); self.folder(o, self.res, self.records())
        d = os.path.join(staged, "prop-6-0"); os.makedirs(d)
        open(os.path.join(d, "peritem.json"), "wb").write(pb)
        json.dump({"status": "verified", "peritem": {"sha256": self.r.sha(pb)}}, open(os.path.join(d, "recovery.json"), "w"))
        self.assertEqual(self.r.write(root, staged, None, "45")[0]["written"], 0)
        self.assertFalse(os.path.exists(os.path.join(o, "peritem.json")))
        # nothing replayed at all (every proposal unverifiable): the outcomes are still logged
        plan2 = os.path.join(self.tmp, "plan2.json")
        json.dump({"replay": [], "unverifiable": ["prop-6-0"]}, open(plan2, "w"))
        self.assertEqual(self.r.write(root, os.path.join(self.tmp, "none"), plan2, "43")[0]["written"], 0)
        self.assertIn('"prop-6-0"', open(os.path.join(root, "proposals", "recovery-log.jsonl")).read())


class NotScoredKeepsTheArm(unittest.TestCase):
    """GPT review of #699 (2026-12-23): when no score comes back, the record job's fallback wrote a result with no task and no
    arm, so a proposal the coin assigned dropped out of the trial without trace. It now reads them from replies/<k>."""
    def test_the_fallback_keeps_task_and_arm(self):
        import judge
        with tempfile.TemporaryDirectory() as d:
            for f, t in (("shown", "history"), ("task", "adult"), ("reply.md", "(no reply: status 0: timed out)")):
                open(os.path.join(d, f), "w").write(t)
            v = judge.one("prop-1-0", "not scored", os.path.join(d, "reproduce.json"), "x", "adult")
            self.assertEqual((v["arm"], v["task"], v["extract"]), ("history", "adult", "not scored"))
        w = open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".github", "workflows", "propose.yml")).read()
        self.assertIn('"not scored" "replies/$k/reproduce.json" x "$d/result.json" "$(cat "replies/$k/task")"', w)
        self.assertIn('cp "$man" "$P/proposals/manifests/$SRC.jsonl"', w)   # kept per run; none: a lost batch
        self.assertIn('>> "$P/proposals/lost.jsonl"', w)
        self.assertIn('man=assignment/manifest.jsonl; [ -f "$man" ] || man=replies/manifest.jsonl', w)
        self.assertIn('judge.py lost "$man" replies', w)   # a batch whose replies came back is not lost
        import propose, re, subprocess
        sed = re.search(r"pol=\$\(sed -n '([^']+)' runner/proposals/propose\.py\)", w).group(1)
        got = subprocess.run(["sed", "-n", sed, propose.__file__], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(got, propose.POLICY)   # the record job reads the trial's policy from propose.py
        self.assertIn('"policy":"%s"', w)
        self.assertNotIn('"not scored" x x', w)

class RecordJob(unittest.TestCase):
    """GPT review #248: the record step of propose.yml itself, run with bash against a local origin, for each way the artifacts
    can arrive: all of them, no replies, no assignment upload, neither. No network, no model, no key."""
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def step(self):
        lines = open(os.path.join(self.ROOT, ".github", "workflows", "propose.yml")).read().splitlines()
        i = next(i for i, l in enumerate(lines) if l.strip() == "- name: ledger, proposals branch and leaderboard")
        i = next(j for j in range(i, len(lines)) if lines[j].strip() == "run: |") + 1
        body = []
        for l in lines[i:]:
            if l.strip() and not l.startswith(" " * 10):
                break
            body.append(l[10:])
        return "\n".join(body).replace("${{ github.token }}", "x").replace("${{ github.repository }}", "o/r")

    def batch(self, tmp, have):
        """The record step's inputs, as the jobs before it leave them, keeping only the artifacts named in have."""
        import propose
        out = os.path.join(tmp, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            propose.main([out, "3", "0", "--history", os.path.join(tmp, "nohist"), "--assign-only"])
        work = os.path.join(tmp, "work")
        os.makedirs(work)
        if "assignment" in have:
            os.makedirs(os.path.join(work, "assignment"))
            shutil.copy(os.path.join(out, "manifest.jsonl"), os.path.join(work, "assignment"))
        if "replies" in have:   # slot 0 answered and scored; slots 1 and 2 never asked, the job stopped
            shutil.copytree(out, os.path.join(work, "replies"))
            for k in ("1", "2"):
                if "partial" in have:
                    shutil.rmtree(os.path.join(work, "replies", k))
            open(os.path.join(work, "replies", "0", "reply.md"), "w").write("(no reply: status 503: x)")
            open(os.path.join(work, "replies", "calls.jsonl"), "w").write(json.dumps({"engine": "nvidia", "model": "m", "status": 503}) + "\n")
        return work

    def run_step(self, have):
        import shutil as sh
        if not (sh.which("bash") and sh.which("git")):
            self.skipTest("needs bash and git")
        with tempfile.TemporaryDirectory() as tmp:
            git = lambda *a, cwd=tmp: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True,
                                                     env=dict(os.environ, HOME=tmp, GIT_CONFIG_GLOBAL=os.path.join(tmp, "gitconfig")))
            origin = os.path.join(tmp, "origin.git")
            git("init", "-q", "--bare", origin)
            seed = os.path.join(tmp, "seed")
            os.makedirs(os.path.join(seed, "ledger"))
            open(os.path.join(seed, "ledger", "budget.json"), "w").write("{}")
            git("init", "-q", "-b", "worker-runs", seed)
            git("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A", cwd=seed)
            git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ledger", cwd=seed)
            git("push", "-q", origin, "worker-runs", cwd=seed)
            work = self.batch(tmp, have)
            for d in ("runner", "worker", "tasks", "router", "experiments"):
                if os.path.exists(os.path.join(self.ROOT, d)):
                    os.symlink(os.path.join(self.ROOT, d), os.path.join(work, d))
            git("init", "-q", cwd=work)
            git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x", cwd=work)
            git("remote", "add", "origin", origin, cwd=work)
            bin_ = os.path.join(tmp, "bin")
            os.makedirs(bin_)
            with open(os.path.join(bin_, "gh"), "w") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(os.path.join(bin_, "gh"), 0o755)
            os.makedirs(os.path.join(tmp, "rt"))
            env = dict(os.environ, HOME=tmp, GIT_CONFIG_GLOBAL=os.path.join(tmp, "gitconfig"), PATH=bin_ + os.pathsep + os.environ["PATH"],
                       RUNNER_TEMP=os.path.join(tmp, "rt"), RUN="propose-77", SRC="77", RESCORE="", DRY="", N="3", START="0",
                       PROPOSE_RESULT="success" if "partial" not in have and len(have) == 2 else "failure", GITHUB_STEP_SUMMARY=os.path.join(tmp, "summary"))
            r = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", self.step()], cwd=work, env=env, capture_output=True, text=True, timeout=300)
            rc = 0 if env["PROPOSE_RESULT"] == "success" else 1   # a failed propose job ends the step red after recording, without chaining
            self.assertEqual(r.returncode, rc, r.stdout[-1500:] + r.stderr[-1500:])
            if rc:
                self.assertIn("propose step failed: not chaining", r.stdout)
            show = lambda path: subprocess.run(["git", "--git-dir", origin, "show", f"proposals:proposals/{path}"], capture_output=True, text=True)
            got = {}
            for k in range(3):
                x = show(f"prop-77-{k}/result.json")
                got[k] = json.loads(x.stdout) if x.returncode == 0 else None
            return got, show("manifests/77.jsonl").returncode == 0, show("lost.jsonl").stdout

    def test_every_slot_is_kept_however_the_artifacts_arrive(self):
        import propose
        for have in (("assignment", "replies"), ("assignment",), ("replies",), ("replies", "partial"), ()):
            with self.subTest(have=have):
                got, kept, lost = self.run_step(have)
                if not have:   # nothing arrived: the batch is counted as lost, with the trial's policy
                    self.assertEqual(got, {0: None, 1: None, 2: None})
                    self.assertEqual(json.loads(lost)["policy"], propose.POLICY)
                    continue
                self.assertTrue(kept)
                self.assertEqual(lost, "")
                for k, v in got.items():
                    self.assertEqual((v["extract"], v["assignment"]["policy"]), ("not scored", propose.POLICY), (k, v))
                    self.assertTrue(v["not_scored_why"].startswith("no reply recorded" if (k or "replies" not in have) else "no model reply"), v)

class NativeConstruction(unittest.TestCase):
    """Contract/producer controls; no candidate execution in unit tests."""

    def setUp(self):
        from runner.proposals import native_construct as NC
        self.nc = NC
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        from pathlib import Path
        self.root = Path(self.tmp.name)

    def evidence(self, task, name, alter=None):
        nc = self.nc
        t, native = nc.contract(task)
        code = nc.source(nc.REPO / "runner" / "candidates" / name, t["card"])
        row = dict(code=nc.hashes(code), lane="pure", invalid=False,
                   counter_exit=[0, 0], items=[dict(score=0)] * t["card"]["items"]["dev"])
        d = dict(task=task, split="dev", n=t["card"]["items"]["dev"],
                 metric=t["card"]["metric"], floor=dict(baseline=t["card"]["floor"]),
                 candidates={name: row}, digests=native)
        if alter:
            alter(d)
        p = self.root / (task + ".json")
        p.write_text(json.dumps(d))
        return p

    def frozen(self, task="sat", name="sat-walksat", suffix="a"):
        p = self.evidence(task, name)
        out = self.root / suffix
        m, sha = self.nc.freeze(task, [p], out, variants=2)
        self.assertEqual(m["status"], "frozen")
        return out, m, sha

    def test_contracts_across_existing_cards(self):
        nc = self.nc
        expected = {
            "optdigits": ("label", "majority", False, 1),
            "adult": ("label", "majority", False, 1),
            "text": ("label", "majority", False, 1),
            "anomaly": ("label", "majority", False, 1),
            "drift": ("label", "majority", True, 1),
            "sat": ("check.py", "sat-zeros", False, 255),
            "minif2f": ("check.py", "proof-unknown", False, 65536),
            "minif2f_lean": ("check.py", "lean-sorry", False, 65536),
        }
        for name, want in expected.items():
            with self.subTest(name=name):
                t, native = nc.contract(name)
                c = t["card"]
                self.assertEqual((c["checker"], c["floor"], c.get("feedback", False),
                                  c["output"]["max_len"]), want)
                self.assertIn(c["floor"], c["baselines"])
                self.assertIn(nc.R.rel(t["checker"]), {x["name"] for x in native})
        with self.assertRaises(ValueError):
            nc.contract("../sat")

    def test_real_sat_and_feedback_artifacts_generate_distinct_bytes(self):
        nc = self.nc
        for task, name, prefix in (("sat", "sat-walksat", "native-"),
                                   ("drift", "online-logreg", "online-native-"),
                                   ("optdigits", "label-linear", "native-")):
            with self.subTest(task=task):
                out, m, _ = self.frozen(task, name, task)
                self.assertEqual(len(m["mutations"]), 2)
                self.assertEqual(m["parent"]["name"], name)
                parent = m["candidates"][name]
                children = [x["candidate"] for x in m["mutations"]]
                self.assertEqual(len(set(children)), 2)
                for child in children:
                    self.assertTrue(child.startswith(prefix))
                    code = nc.source(out / "candidates" / child, nc.contract(task)[0]["card"])
                    self.assertEqual(nc.hashes(code), m["candidates"][child])
                    self.assertEqual(m["candidates"][child]["infer.c"], parent["infer.c"])
                    self.assertNotEqual(m["candidates"][child]["train.py"], parent["train.py"])

    def test_deterministic_freeze_and_no_source_execution(self):
        from unittest.mock import patch
        p = self.evidence("sat", "sat-walksat")
        with patch.object(self.nc.subprocess, "run", side_effect=AssertionError("executed")):
            m, sha = self.nc.freeze("sat", [p], self.root / "a", variants=2)
            n, sha2 = self.nc.freeze("sat", [p], self.root / "b", variants=2)
        self.assertEqual(m, n)
        self.assertEqual(sha, sha2)
        self.assertEqual(m["status"], "frozen")
        self.assertEqual([x["before"] for x in m["mutations"]], ["500", "200000"])

    def test_mutation_ignores_index_and_does_not_execute(self):
        code = {"train.py": b"x = f(sys.argv[4], 10)\nraise RuntimeError('never execute')\n",
                "infer.c": b"untouched"}
        edits = list(self.nc.mutations(code))
        self.assertEqual(len(edits), 1)
        self.assertIn(b"sys.argv[4], 5", edits[0][0]["train.py"])
        self.assertEqual(edits[0][0]["infer.c"], code["infer.c"])

    def test_stale_missing_and_sealed_evidence_abstain(self):
        for idx, alter in enumerate((
                lambda d: d.update(split="test"),
                lambda d: d.update(task="drift"),
                lambda d: d["digests"].append(d["digests"][0]),
                lambda d: d.update(digests=[]),
                lambda d: d["candidates"]["sat-walksat"]["code"].update({"train.py": "bad"}),
                lambda d: d["candidates"]["sat-walksat"].update(invalid=True),
                lambda d: d["candidates"]["sat-walksat"].update(counter_exit=[0, 1]),
                lambda d: d["candidates"]["sat-walksat"]["items"][0].update(score="invalid"))):
            with self.subTest(idx=idx):
                p = self.evidence("sat", "sat-walksat", alter)
                m, sha = self.nc.freeze("sat", [p], self.root / str(idx), variants=2)
                self.assertEqual(m["status"], "abstain")
                self.assertEqual(m["candidates"], {})
                with self.assertRaises(ValueError):
                    self.nc.execute(self.root / str(idx), sha, self.root)

    def test_proof_floor_without_mutable_mechanism_abstains(self):
        for task, name in (("minif2f", "proof-unknown"), ("minif2f_lean", "lean-sorry")):
            p = self.evidence(task, name)
            m, _ = self.nc.freeze(task, [p], self.root / task, variants=2)
            self.assertEqual(m["status"], "abstain")
            self.assertEqual(m["reason"], "no compatible source with an applicable mutation")

    def mock_runner(self, args, check=True):
        from pathlib import Path
        nc = self.nc
        task = args[args.index("--task") + 1]
        t, _ = nc.contract(task)
        tail = args[args.index("--cand") + 1:]
        paths = []
        for arg in tail:
            if arg.startswith("--"):
                break
            paths.append(arg)
        cs = [nc.R.cand(p) for p in paths]
        out = Path(args[args.index("--out") + 1])
        if args[3] == "reproduce":
            value = [dict(candidate=c["name"], task=task, lane="pure",
                          identical=True, sha256=["1" * 64] * 2) for c in cs]
        else:
            value = dict(task=task, split="dev", n=t["card"]["items"]["dev"],
                         metric=t["card"]["metric"], floor=dict(baseline=t["card"]["floor"]),
                         rounds=int(args[args.index("--rounds") + 1]),
                         digests=nc.R.digests(t, cs),
                         candidates={c["name"]: dict(code=nc.hashes(nc.source(c["dir"], t["card"])),
                                                     weights_sha256="1" * 64) for c in cs})
        out.write_text(json.dumps(value))

    def test_execute_only_native_runner_and_baselines(self):
        from unittest.mock import patch
        out, m, sha = self.frozen("drift", "online-logreg")
        with patch.object(self.nc.subprocess, "run", side_effect=self.mock_runner) as run:
            self.nc.execute(out, sha, self.root / "built")
        result = self.nc.read_json(out / "execution.json")
        self.assertEqual(result["status"], "outputs_matched")
        self.assertEqual(result["evaluation_sha256"], self.nc.R.sha_file(str(out / "evaluation.json")))
        self.assertEqual(run.call_count, 2)
        a, b = [x.args[0] for x in run.call_args_list]
        self.assertEqual(a[2], str(self.nc.REPO / "runner" / "run.py"))
        self.assertEqual(a[3], "reproduce")
        self.assertEqual(b[3], "evaluate")
        self.assertEqual(b[b.index("--split") + 1], "dev")
        for name in m["candidates"]:
            self.assertIn(str(out / "candidates" / name), a)
            self.assertIn(str(out / "candidates" / name), b)
        self.assertTrue(all(x.kwargs["check"] for x in run.call_args_list))

    def test_failed_reproduction_halts_and_modified_bytes_refused(self):
        from unittest.mock import patch
        out, m, sha = self.frozen()
        with patch.object(self.nc.subprocess, "run",
                          side_effect=subprocess.CalledProcessError(1, "reproduce")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                self.nc.execute(out, sha, self.root)
            self.assertEqual(run.call_count, 1)
        with patch.object(self.nc.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "manifest identity"):
                self.nc.execute(out, "wrong", self.root)
            p = out / "candidates" / m["mutations"][0]["candidate"] / "train.py"
            p.write_bytes(p.read_bytes() + b"\n# changed")
            with self.assertRaisesRegex(ValueError, "frozen candidate changed"):
                self.nc.execute(out, sha, self.root)
            run.assert_not_called()


    def test_output_identity_and_between_stage_mutation_fail_closed(self):
        from unittest.mock import patch
        out, m, sha = self.frozen()
        def bad_weights(args, check=True):
            self.mock_runner(args, check)
            if args[3] == "evaluate":
                p = out / "evaluation.json"
                d = self.nc.read_json(p)
                d["candidates"][m["parent"]["name"]]["weights_sha256"] = "2" * 64
                p.write_text(json.dumps(d))
        with patch.object(self.nc.subprocess, "run", side_effect=bad_weights):
            with self.assertRaisesRegex(ValueError, "differs from reproduced"):
                self.nc.execute(out, sha, self.root)
        self.assertFalse((out / "execution.json").exists())
        out, m, sha = self.frozen(suffix="b")
        def changed(args, check=True):
            self.mock_runner(args, check)
            p = out / "candidates" / m["parent"]["name"] / "train.py"
            p.write_bytes(p.read_bytes() + b"\n# changed between stages")
        with patch.object(self.nc.subprocess, "run", side_effect=changed) as run:
            with self.assertRaisesRegex(ValueError, "frozen candidate changed"):
                self.nc.execute(out, sha, self.root)
            self.assertEqual(run.call_count, 1)

    def test_dangling_output_symlink_is_refused(self):
        from unittest.mock import patch
        out, _, sha = self.frozen()
        (out / "evaluation.json").symlink_to(self.root / "not-created")
        with patch.object(self.nc.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "outputs already exist"):
                self.nc.execute(out, sha, self.root)
            run.assert_not_called()

    def test_generated_artifact_can_be_next_source(self):
        nc = self.nc
        out, m, _ = self.frozen()
        child = m["mutations"][0]["candidate"]
        t, native = nc.contract("sat")
        record = dict(task="sat", split="dev", n=t["card"]["items"]["dev"],
                      metric=t["card"]["metric"], floor=dict(baseline=t["card"]["floor"]),
                      candidates={child: dict(code=m["candidates"][child], lane="pure",
                                              invalid=False, counter_exit=[0, 0],
                                              items=[dict(score=0)] * t["card"]["items"]["dev"])},
                      digests=native)
        p = self.root / "next.json"
        p.write_text(json.dumps(record))
        n, _ = nc.freeze("sat", [p], self.root / "next", variants=1,
                         roots=[out / "candidates"])
        self.assertEqual(n["status"], "frozen")
        self.assertEqual(n["parent"]["name"], child)
        self.assertEqual(n["mutations"][0]["before"], "250")

    def test_historical_records_report_compatibility_not_fresh_score(self):
        nc = self.nc
        for task, record in (
            ("sat", "2026-11-19-p3-step1/ci/dev-sat.json"),
            ("drift", "2026-12-03-k144/dryrun-dev-drift.json"),
        ):
            p = nc.REPO / "runner" / "results" / record
            t, native = nc.contract(task)
            d = nc.read_json(p)
            same = nc.compatible(d, t, native)
            m, _ = nc.freeze(task, [p], self.root / task, variants=2)
            print("native-contract historical", task, "identity", same, "status", m["status"],
                  "variants", len(m["mutations"]))
            if not same:
                self.assertEqual(m["status"], "abstain")



class Revisit(unittest.TestCase):
    """revisit.py (2026-12-30): saved failures a changed constraint may undo are picked once per key, and a revisit is written
    beside the original record, never over it."""

    def _prop(self, root, name, result, reply=None, files=None):
        d = os.path.join(root, name)
        os.makedirs(d)
        json.dump(result, open(os.path.join(d, "result.json"), "w"))
        open(os.path.join(d, "task"), "w").write(result.get("task", "optdigits") + "\n")
        open(os.path.join(d, "reply.md"), "w").write(reply if reply is not None else GOOD)
        for f, t in (files or {}).items():
            open(os.path.join(d, f), "w").write(t)
        return d

    def _root(self, root):
        src = "```hypothesis\nh\n```\n```python\n" + KnownFix.SRC + "```\n```c\nint main(void){return 0;}\n```\n"
        self._prop(root, "prop-100-0", {"name": "prop-100-0", "task": "optdigits", "valid": False}, src,
                   {"reproduce.txt": "FAILED: prop-100-0 on optdigits: train.py exited 1:\n" + KnownFix.LOG})
        self._prop(root, "prop-101-0", {"name": "prop-101-0", "task": "anomaly", "valid": False, "extract": "not scored"},
                   files={"reproduce.txt": "FAILED: prop-101-0 on anomaly: train.py exited 139:\n\n"})
        self._prop(root, "prop-102-0", {"name": "prop-102-0", "task": "text", "valid": False},
                   files={"reproduce.txt": "FAILED: prop-102-0 on text: train.py exited 1:\nNameError: name 'L' is not defined\n"})
        self._prop(root, "prop-103-0", {"name": "prop-103-0", "task": "optdigits", "valid": True},
                   files={"reproduce.txt": "FAILED: prop-103-0 on optdigits: train.py exited 139:\n"})   # valid: nothing to revisit
        self._prop(root, "prop-104-0", {"name": "prop-104-0", "task": "optdigits", "valid": False, "fixes": 1}, src,
                   {"reproduce.txt": KnownFix.LOG, "fixes.json": "[]"})   # already repaired when it was scored

    def _pick(self, root, picked, n=5):
        import revisit
        xs = revisit.pick(root, n)
        for x in xs:
            os.makedirs(os.path.join(picked, x["name"]))
            json.dump(x, open(os.path.join(picked, x["name"], "revisit.json"), "w"))
        return xs

    def test_pick_takes_only_what_a_changed_constraint_may_undo(self):
        import revisit, known_fix
        with tempfile.TemporaryDirectory() as root:
            self._root(root)
            got = revisit.candidates(root)
            self.assertEqual([(x["name"], x["class"]) for x in got], [("prop-100-0", "repair"), ("prop-101-0", "retry-segfault")])
            self.assertEqual(got[0]["key"], f"known_fix-{known_fix.RULE}-v{known_fix.VERSION}")
            self.assertEqual(len(revisit.pick(root, 1)), 1)

    def test_record_writes_beside_the_original_and_only_once_per_key(self):
        import revisit
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as picked, tempfile.TemporaryDirectory() as scored:
            self._root(root)
            before = open(os.path.join(root, "prop-101-0", "result.json")).read()
            for x in self._pick(root, picked):
                d = os.path.join(scored, x["name"]); os.makedirs(os.path.join(d, "records"))
                json.dump({"name": x["name"], "task": x["task"], "valid": x["name"] == "prop-101-0", "beats_linear": False,
                           "mean": 0.9, "se": 0.01, "ir_per_item": 5.0}, open(os.path.join(d, "result.json"), "w"))
                open(os.path.join(d, "records", "c.json"), "w").write("{}")
            lines = revisit.record(root, picked, scored, "revisit-1")
            self.assertEqual(sorted(l["name"] for l in lines), ["prop-100-0", "prop-101-0"])
            self.assertEqual(open(os.path.join(root, "prop-101-0", "result.json")).read(), before)   # the original stands
            self.assertTrue(os.path.isfile(os.path.join(root, "revisits", "prop-101-0", "retry-1", "result.json")))
            self.assertTrue(os.path.isfile(os.path.join(root, "revisits", "prop-101-0", "retry-1", "records", "c.json")))
            self.assertEqual(revisit.record(root, picked, scored, "revisit-2"), [])   # the same batch again writes nothing
            self.assertEqual(revisit.candidates(root), [])                            # and nothing is picked twice under one key

    def test_a_lost_score_is_tried_again_once(self):
        import revisit
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as scored:
            self._root(root)
            for t in (1, 2):
                with tempfile.TemporaryDirectory() as picked:
                    x = self._pick(root, picked, 1)[0]
                    self.assertEqual(x["name"], "prop-100-0")   # lost once: picked again
                    (line,) = revisit.record(root, picked, scored, f"revisit-{t}")   # the score job left nothing
                    self.assertTrue(line["lost"])
            self.assertNotIn("prop-100-0", [c["name"] for c in revisit.candidates(root)])   # lost twice: done
            by, left = revisit.summary(root)
            self.assertEqual((by, left), ({}, 1))

    def test_record_trusts_only_the_pick_and_known_keys(self):
        import revisit
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as picked, tempfile.TemporaryDirectory() as scored:
            self._root(root)
            for name, meta in (("prop-100-0", {"name": "prop-100-0", "key": "..", "class": "repair"}),
                               ("prop-101-0", {"name": "prop-101-0", "key": "retry-1", "class": "repair"}),   # key of another class
                               ("prop-999-0", {"name": "prop-999-0", "key": "retry-1", "class": "retry-segfault"}),   # no such proposal
                               ("prop-102-0", ["not", "a", "dict"])):
                os.makedirs(os.path.join(picked, name)); os.makedirs(os.path.join(scored, name))
                json.dump(meta, open(os.path.join(picked, name, "revisit.json"), "w"))
                json.dump({"valid": True}, open(os.path.join(scored, name, "result.json"), "w"))
            # a revisit.json in the score job's output is never read
            json.dump({"name": "prop-104-0", "key": "retry-1", "class": "retry-segfault"}, open(os.path.join(scored, "prop-102-0", "revisit.json"), "w"))
            self.assertEqual(revisit.record(root, picked, scored, "revisit-1"), [])
            self.assertFalse(os.path.exists(os.path.join(root, "revisits", "result.json")))


if __name__ == "__main__":
    unittest.main()
