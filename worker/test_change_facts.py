"""Tests for worker/change_facts.py and its use by the coder job and the tier (Q100). Run: python3 -m unittest worker/test_change_facts.py
The cases are drafts from the record, cut down: the run number is where each comes from."""
import json, os, re, subprocess, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "router"))
import change_facts as F  # noqa: E402

TREE = {
    "worker/fulltext.py": "\"\"\"Full text.\"\"\"\nfrom research_job import strip_html\n\n\ndef results_text(html, max_chars):\n    \"\"\"The results section as text.\"\"\"\n"
                          "    return strip_html(html)[:max_chars]\n\n\ndef arxiv_html_url(arxiv_id):\n    return 'https://arxiv.org/html/' + arxiv_id\n",
    "worker/research_job.py": "import numpy\n\n\ndef strip_html(t):\n    return t\n",
    "worker/pr_sync.py": "WATCHED = 12\n\n\ndef plan(q, *, now=None):\n    return q\n\n\ndef _set():\n    global LATE\n    LATE = 1\n",
    "worker/shadow_sched.py": "def due_times(cron, start, end=None):\n    return []\n",
    "worker/test_worker.py": "import os, sys, unittest\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n\n\nclass A(unittest.TestCase):\n"
                             "    def test_a(self):\n        import pr_sync as S\n        self.assertTrue(S.plan(1))\n",
    "runner/proposals/judge.py": "def front(rs):\n    return [dict(r, beats_bar=1) for r in rs]\n",
    "router/analysis/variance.py": "import sys\nROWS = sys.argv[1:]\n\n\ndef spread(x):\n    return x\n",
    "experiments/test_experiments.py": "import os, sys, unittest\nHERE = os.path.dirname(os.path.abspath(__file__))\nsys.path.insert(0, HERE)\n\n\n"
                                       "class E(unittest.TestCase):\n    def test_e(self):\n        self.assertTrue(HERE)\n",
    "experiments/README.md": "Each experiment has PLAN, run and rule. Results name the cost_usd of a run.\n",
}


def repo(d, tree=TREE):
    for p, s in tree.items():
        os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
        open(os.path.join(d, p), "w").write(s)
    for a in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", "-C", d, *a], check=True)
    return d


class FactNames(unittest.TestCase):
    def test_a_name_of_another_function_does_not_count(self):
        for src, want in (("def f():\n    import math\n    return math.pi\n\n\ndef g():\n    return math.e\n", {"math": 7}),   # K395 run 51124968733: the tests passed
                          ("class T:\n    def a(self):\n        now = 1\n        return now\n\n    def b(self):\n        return now\n", {"now": 7}),   # K318 run 49870542750
                          ("def a(x):\n    return x\n\n\ndef ids(xs):\n    return {i for i in (a(y) for y in x)}\n", {"x": 6}),
                          ("class A:\n    x = 1\n\n    def f(self):\n        return x\n", {"x": 5}),
                          ("def f():\n    z = 1\n\n\nprint(z)\n", {"z": 5})):
            self.assertEqual(F.unbound(src), want, src)

    def test_what_python_can_see_is_bound(self):
        for src in ("import os\n\n\ndef f(x):\n    return [x for y in os.listdir('.')]\n", "def f():\n    y = 1\n\n    def g():\n        return y\n    return g\n",
                    "def f():\n    global K\n    import os as K\n\n\ndef g():\n    return K\n", "def f():\n    return i\n\n\nfor i in range(3):\n    pass\n",
                    "try:\n    pass\nexcept Exception as e:\n    print(e)\n", "def g():\n    return __file__, __name__, len\n",
                    "def g():\n    return nope\n",   # bound nowhere in the file: static_problems reports it, once is enough
                    "from os.path import *\n\n\ndef f():\n    a = 1\n\n\ndef g():\n    return a\n", "def broken(:\n"):
            self.assertEqual(F.unbound(src), {}, src)


class FactCalls(unittest.TestCase):
    def fits(self, params, args, deco=""):
        fn = F.parse(f"{deco}\ndef f({params}):\n    pass\n").body[0]
        return F.misfit(F.parse(f"f({args})").body[0].value, fn)

    def test_a_call_the_signature_cannot_take(self):
        self.assertIn("'max_chars'", self.fits("html, max_chars", "h"))
        self.assertIn("at most 1 positional", self.fits("a", "1, 2"))
        self.assertIn("no parameter 'allow_paid'", self.fits("engine, n", "1, 2, allow_paid=True"))   # G2 run 44824377734
        self.assertIn("'k'", self.fits("a, *, k", "1"))
        self.assertIn("no parameter 'a'", self.fits("a, /, b=1", "1, a=2"))

    def test_a_call_that_fits_or_cannot_be_told(self):
        for params, args in (("a, b=2", "1"), ("a, b", "1, b=2"), ("a, *r", "1, 2, 3"), ("a, **k", "1, z=3"), ("a, b", "*x"), ("a, b", "**x"), ("a, *, k=1", "a=1")):
            self.assertIsNone(self.fits(params, args), (params, args))
        self.assertIsNone(self.fits("a", "1, 2", deco="@wrap"))   # a decorator may change what it takes


class FactLook(unittest.TestCase):
    """One change over the small repository above -> what look() says."""

    def look(self, new, test="worker/test_worker.py", item=None, tree=TREE):
        with tempfile.TemporaryDirectory() as d:
            repo(d, tree)
            files = {p: tree.get(p, "") for p in new}
            code = {"files": [p for p in new if p != test], "test": test}
            return F.look(d, files, new, dict({"title": "t", "next": "n", "code": code}, **(item or {})))

    def add(self, path, more):
        return {path: TREE[path] + more}

    def test_a_name_the_module_does_not_define(self):
        p, _ = self.look(self.add("worker/test_worker.py", "\n    def test_b(self):\n        import pr_sync as S\n        S.reconcile(1)\n"))
        self.assertEqual(len(p), 1)
        self.assertIn("worker/test_worker.py:12: worker/pr_sync.py defines no 'reconcile'; it defines _set, plan", p[0])

    def test_one_alias_for_two_modules_in_two_tests(self):
        """K222 run 48778937430 was merged: `S` is pr_sync in one test and shadow_sched in the next."""
        p, f = self.look(self.add("worker/test_worker.py", "\n    def test_b(self):\n        import shadow_sched as S\n        self.assertEqual(S.due_times('* * * * *', 1), [])\n"))
        self.assertEqual(p, [])
        self.assertIn("worker/shadow_sched.py:1 def due_times(cron, start, end=None)", f)
        std = {"worker/x.py": "import pr_sync as S\n\n\ndef f():\n    import json as S\n    return S.dumps(1)\n\n\ndef g(S):\n    return S.anything\n\n\ndef h():\n    S = 1\n    return S.real\n"}
        self.assertEqual(self.look(std)[0], [])   # an import, a parameter or a variable of the function hides the module

    def test_what_a_module_has_without_a_def(self):
        p, _ = self.look(self.add("worker/test_worker.py", "\n    def test_b(self):\n        import pr_sync\n        self.assertEqual(pr_sync.WATCHED, pr_sync.LATE)\n        pr_sync.OTHER = 3\n"))
        self.assertEqual(p, [])   # a constant, a global set in a function, and an attribute the test itself sets

    def test_patching_what_is_not_there(self):
        body = "\n    def test_b(self):\n        import pr_sync\n        with mock.patch.object(pr_sync, 'reconcile'%s):\n            pass\n"
        self.assertIn("defines no 'reconcile'", self.look(self.add("worker/test_worker.py", body % ""))[0][0])
        self.assertEqual(self.look(self.add("worker/test_worker.py", body % ", create=True"))[0], [])

    def test_a_call_with_an_argument_missing(self):
        p, _ = self.look(self.add("worker/test_worker.py", "\n    def test_b(self):\n        from fulltext import results_text\n        results_text('<p>')\n"))
        self.assertIn("results_text() misses its argument 'max_chars'; it is worker/fulltext.py:5 def results_text(html, max_chars)", p[0])

    def test_a_module_that_cannot_be_loaded_where_the_test_runs(self):
        """K319, K324, K358, K366: `from worker.fulltext import ...` works, but that file then imports a neighbour by its bare name."""
        new = {"experiments/reach.py": "from worker.fulltext import results_text\n\nPLAN = 'p'\n\n\ndef run():\n    return results_text('', 5)\n"}
        p, _ = self.look(new, test="experiments/test_experiments.py")
        self.assertEqual(len(p), 1, p)
        self.assertRegex(p[0], r"worker/fulltext\.py:2: `import research_job` fails when the tests run: it is worker/research_job\.py, .* puts worker/ on sys\.path")
        ok = {"experiments/reach.py": "import os, sys\nsys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'worker'))\n"
                                      + new["experiments/reach.py"].replace("worker.fulltext", "fulltext")}
        self.assertEqual(self.look(ok, test="experiments/test_experiments.py")[0], [])

    def test_a_folder_added_in_one_test_is_no_help_to_another(self):
        more = ("\n    def test_b(self):\n        sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'runner', 'proposals'))\n        import judge\n        self.assertTrue(judge.front([1]))\n"
                "\n    def test_c(self):\n        import judge\n        self.assertTrue(judge)\n")
        p, f = self.look(self.add("experiments/test_experiments.py", more), test="experiments/test_experiments.py")
        self.assertEqual([x.split(":")[1] for x in p], ["16"])   # test_c's import, not test_b's
        loop = more.split("\n    def test_c")[0].replace("sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'runner', 'proposals'))",
                                                         "for q in ('worker', 'runner/proposals'):\n            sys.path.insert(0, os.path.join(os.path.dirname(HERE), q))")
        self.assertEqual(self.look(self.add("experiments/test_experiments.py", loop), test="experiments/test_experiments.py")[0], [])

    def test_a_module_nobody_has(self):
        """K314 run 49980135545: aim_scores was another item's file, not there yet. numpy is imported by a file of the repository."""
        body = "\n    def test_b(self):\n        import numpy\n        import %s\n"
        self.assertIn("`import aim_scores` fails when the tests run: no file of that name", self.look(self.add("worker/test_worker.py", body % "aim_scores"))[0][0])
        self.assertEqual(self.look(self.add("worker/test_worker.py", body % "json"))[0], [])
        soft = "\n    def test_b(self):\n        try:\n            import lief\n        except ImportError:\n            lief = None\n"
        self.assertEqual(self.look(self.add("worker/test_worker.py", soft))[0], [])

    def test_what_failed_before_the_change_is_not_its_fault(self):
        tree = dict(TREE, **{"worker/test_worker.py": TREE["worker/test_worker.py"] + "\n    def test_old(self):\n        import judge\n        import pr_sync\n        pr_sync.nope()\n"})
        new = {"worker/test_worker.py": tree["worker/test_worker.py"].replace("import os, sys, unittest", "import os, sys, unittest\nX = 1")}
        self.assertEqual(self.look(new, tree=tree)[0], [])

    def test_a_path_out_of_the_repository(self):
        """K396 run 51130592591: one dirname too many; the tests passed because they never read the file."""
        src = "import os\n\n\ndef run():\n    here = os.path.dirname(os.path.abspath(__file__))\n    root = %s\n    return os.path.join(root, 'runner', 'x.json')\n"
        bad = self.look({"experiments/e.py": src % "os.path.dirname(os.path.dirname(here))"}, test="experiments/test_experiments.py")[0]
        self.assertTrue(any("'../runner/x.json'" in x for x in bad), bad)
        self.assertEqual(self.look({"experiments/e.py": src % "os.path.dirname(here)"}, test="experiments/test_experiments.py")[0], [])
        lib = "from pathlib import Path\nROOT = Path(__file__).resolve().parents[%d]\nX = ROOT / 'runner' / 'x.json'\n"
        self.assertTrue(self.look({"experiments/e.py": lib % 2}, test="experiments/test_experiments.py")[0])
        self.assertEqual(self.look({"experiments/e.py": lib % 1}, test="experiments/test_experiments.py")[0], [])

    def test_the_facts_a_judge_gets(self):
        new = {"experiments/e.py": "import os, sys\nsys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runner/proposals'))\nimport judge\nfrom router.analysis.variance import spread\n\n\n"
                                   "def run(rs):\n    out = {'made_here': 1}\n    return [r['beats_bar'] + r['_front'] + r.get('cost_usd') + r['asked_for'] + out['made_here'] + spread(1) for r in judge.front(rs)]\n"}
        p, f = self.look(new, test="experiments/test_experiments.py", item={"next": "Count with runner/proposals/judge.py; the key is asked_for. Not worker/gone.py."})
        text = "\n".join(f)
        self.assertEqual(p, [])
        self.assertIn("runner/proposals/judge.py:1 def front(rs)", f)
        self.assertIn("the item names runner/proposals/judge.py, whose functions are: front(rs)", f)
        self.assertIn("importing router/analysis/variance.py runs it as a script: it reads sys.argv at line 2", f)
        self.assertEqual(re.findall(r"key '(\w+)'", text), ["_front"])   # beats_bar and cost_usd are in the repository, asked_for in the item, made_here in the change
        self.assertIn("judge -> runner/proposals/judge.py", text)
        self.assertNotIn("gone.py", text)

    def test_lines_the_file_already_had_say_nothing(self):
        self.assertEqual(self.look({"worker/test_worker.py": TREE["worker/test_worker.py"] + "\nX = 1\n"}), ([], []))
        self.assertEqual(self.look({"worker/README.md": "# hi\n"}), ([], []))
        self.assertEqual(self.look({"worker/x.py": "def broken(:\n"}), ([], []))   # static_problems reports the syntax

    def test_never_more_lines_than_the_cap(self):
        tree = dict(TREE, **{"worker/many.py": "".join(f"def f{i}():\n    pass\n\n\n" for i in range(60))})
        new = {"worker/x.py": "import many\n" + "".join(f"many.f{i}()\n" for i in range(60))}
        self.assertEqual(len(self.look(new, tree=tree)[1]), F.MAX_FACTS)


class FactsInTheCoderJob(unittest.TestCase):
    """draft() with the models stubbed: problems go to the coder once more, facts go above the diff they belong to."""
    FILES = {"worker/x.py": "x = 1\n", "worker/test_worker.py": "# t\n"}

    def draft(self, replies, found, verdicts=("approve",), item=None, test="worker/test_worker.py"):
        import code_job as C, slots
        replies, verdicts, asked = iter(replies), iter(verdicts), []

        def call(engines, pool, model, prompt):
            asked.append((pool, prompt))
            text = next(replies) if pool == "coder" else json.dumps({"verdict": next(verdicts), "reason": "r"})
            return {"ok": True, "status": 200, "text": text}
        with tempfile.TemporaryDirectory() as d:
            json.dump({"item": dict({"id": "K2", "title": "t", "next": "n"}, **(item or {})), "files": self.FILES, "test": test, "prompt": "P"},
                      open(os.path.join(d, "bundle.json"), "w"))
            with mock.patch.object(slots, "chain", lambda slot, *a, **k: [("coder" if slot == "coder" else "judge", "m")]), \
                    mock.patch.object(slots, "call", call), mock.patch.object(C, "arm", lambda i: "one"), mock.patch.object(F, "look", found), \
                    mock.patch.object(slots, "load_outcomes", lambda *a, **k: None):
                C.draft(d)
            return json.load(open(os.path.join(d, "draft.json"))), asked

    @staticmethod
    def reply(x):
        return (f"<<<<<<< SEARCH worker/x.py\nx = 1\n=======\nx = '{x}'\n>>>>>>> REPLACE\n"
                "<<<<<<< SEARCH worker/test_worker.py\n# t\n=======\n# t2\n>>>>>>> REPLACE\nNOTE: n")

    def test_a_problem_costs_one_repair_and_no_review(self):
        found = lambda root, files, new, item: ((["worker/x.py:1: worker/y.py defines no 'z'"], []) if "bad" in new["worker/x.py"] else ([], ["worker/y.py:3 def z()"]))
        r, asked = self.draft([self.reply("bad"), self.reply("good")], found)
        self.assertEqual([p for p, _ in asked], ["coder", "coder", "judge"])
        self.assertIn("worker/y.py defines no 'z'", asked[1][1])
        self.assertIn("x = 'good'", r["proposal"]["edits"][0]["new"])
        self.assertIn("- worker/y.py:3 def z()\n", asked[2][1])
        self.assertLess(asked[2][1].index("ESTABLISHED BY SCRIPT"), asked[2][1].index("DIFF:\n---"))
        self.assertEqual(r["facts"], ["worker/y.py:3 def z()"])
        r, asked = self.draft([self.reply("bad"), self.reply("bad2")], found)
        self.assertEqual([p for p, _ in asked], ["coder", "coder"])   # still broken: no review, nothing proposed
        self.assertEqual(r["proposal"]["edits"], [])
        self.assertIn("x = 'bad'", r["refused_edits"][0]["new"])   # what was refused stays on record

    def test_each_review_gets_the_facts_of_its_own_draft(self):
        """After a refusal the coder repairs the draft: the second review must not read what was found on the first."""
        found = lambda root, files, new, item: ([], [f"seen {new['worker/x.py'].strip()}"])
        r, asked = self.draft([self.reply("first"), self.reply("second")], found, verdicts=("reject", "approve"))
        judged = [q for p, q in asked if p == "judge"]
        self.assertEqual([re.findall(r"- (seen .*)", q) for q in judged], [["seen x = 'first'"], ["seen x = 'second'"]])
        self.assertEqual(r["facts"], ["seen x = 'second'"])
        self.assertFalse(any("ESTABLISHED" in q for p, q in asked if p == "coder"))

    def test_an_experiment_whose_item_asks_for_a_test(self):
        """K354, K366: "add a test in experiments/test_experiments.py", and the draft had none; the refusal ended the attempt."""
        import code_job as C
        new = "<<<<<<< SEARCH experiments/e.py\n=======\nPLAN = 'p'\n>>>>>>> REPLACE\nNOTE: n"
        for ask, coder_calls in (("Create experiments/e.py. Add a test that rule() says holds.", 2), ("Create experiments/e.py with PLAN, run and rule.", 1)):
            with mock.patch.object(FactsInTheCoderJob, "FILES", {"experiments/e.py": "", "experiments/test_experiments.py": "# t\n"}):
                r, asked = self.draft([new, new], lambda *a: ([], []), item={"next": ask}, test="experiments/test_experiments.py")
            self.assertEqual([p for p, _ in asked if p == "coder"], ["coder"] * coder_calls, ask)
            self.assertEqual(any("the edits add no test" in q for _, q in asked), coder_calls == 2)
        self.assertFalse(C.ASKS_TEST.search("Measure the latest contest results"))

    def test_a_fault_in_the_script_costs_nothing(self):
        def broken(*a):
            raise RuntimeError("x")
        with mock.patch("sys.stderr"):
            r, asked = self.draft([self.reply("good")], broken)
        self.assertEqual(len(r["proposal"]["edits"]), 2)
        self.assertNotIn("ESTABLISHED", asked[-1][1])   # nothing was looked up, so nothing is vouched for
        self.assertIsNone(r["facts"])


class MainFails(unittest.TestCase):
    """2026-12-10/11: 21 drafts refused because a package the tests import was missing where they ran."""

    def run_job(self, new_test, tree=None):
        import code_job as C
        tree = tree or {"worker/x.py": "x = 1\n", "worker/test_x.py": "import unittest\nimport nopackage_here\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n        pass\n"}
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
            repo(d, tree)
            b = {"item": {"id": "K1", "code": {"files": ["worker/x.py", "worker/new.py"], "test": "worker/test_x.py"}, "touches": ["worker/x.py", "worker/new.py"]},
                 "files": {"worker/x.py": tree["worker/x.py"], "worker/test_x.py": tree["worker/test_x.py"], "worker/new.py": ""}, "test": "worker/test_x.py"}
            edits = [{"path": "worker/x.py", "old": "x = 1", "new": "x = 2"}, {"path": "worker/new.py", "old": "", "new": "y = 1\n"},
                     {"path": "worker/test_x.py", "old": "        pass\n", "new": new_test}]
            json.dump(b, open(os.path.join(out, "bundle.json"), "w"))
            json.dump({"proposal": {"edits": edits}, "review": {"verdict": "approve"}}, open(os.path.join(out, "draft.json"), "w"))
            with mock.patch.object(C, "CI_TESTS", []), mock.patch("builtins.print"):
                C.test(d, out)
                t = json.load(open(os.path.join(out, "test.json")))
                left = open(os.path.join(d, "worker/x.py")).read(), os.path.exists(os.path.join(d, "worker/new.py"))
                C.apply(d, out)
            return t, json.load(open(os.path.join(out, "result.json"))), left

    def test_a_fault_of_the_place_is_not_the_changes(self):
        t, res, left = self.run_job("        self.assertTrue(1)\n")
        self.assertEqual(t["main_fails"], ["worker/test_x.py"])
        self.assertEqual((res["result"], left), ("failed_call", ("x = 1\n", False)))
        self.assertIn("worker/test_x.py fail without the change too", res["why"][0])
        import transitions
        self.assertEqual(transitions.classify(res, True, "none"), "failed")   # counted, so a broken main cannot be retried for ever

    def test_a_fault_of_the_change_is(self):
        tree = {"worker/x.py": "x = 1\n", "worker/test_x.py": "import unittest\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n        pass\n"}
        t, res, _ = self.run_job("        self.assertTrue(0)\n", tree)
        self.assertEqual((t["main_fails"], res["result"]), ([], "tests_failed"))

    def test_main_red_for_another_reason_is_no_excuse(self):
        tree = {"worker/x.py": "x = 1\n", "worker/test_x.py": "import unittest\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n        pass\n\n"
                                                              "    def test_old(self):\n        self.assertTrue(0)\n"}
        t, res, _ = self.run_job("        self.assertTrue(0)\n", tree)   # test_old fails on main; test_a only with the change
        self.assertEqual((t["main_fails"], res["result"]), ([], "tests_failed"))


class FactsInTheTier(unittest.TestCase):
    ITEM = {"id": "X1", "title": "t", "next": "n", "status": "review", "code": {"files": ["worker/x.py"], "test": "worker/test_worker.py"},
            "runs": [{"outcome": "pr", "where": "https://github.com/o/r/pull/7", "run": "RUN", "why": ["code change: tests passed; a PR for the next tier"]}]}

    def test_the_facts_of_a_pr(self):
        import tier as TI
        files = [{"filename": "worker/x.py", "patch": "+x"}, {"filename": "worker/README.md", "patch": "+y"}]
        with mock.patch.object(TI, "head_text", lambda p, ref: "import nothing_here\n" if ref == "abc" else None):
            got = TI.pr_facts(self.ITEM, files, "abc")
            self.assertIn("worker/test_worker.py and the other suites of code_job.CI_TESTS ran with this change", got[0])
            self.assertIn("(RUN)", got[0])
            self.assertEqual(TI.pr_facts(self.ITEM, files, "other"), [])   # a file that could not be read: nothing is vouched for
            self.assertFalse(any("ran with this change" in x for x in TI.pr_facts(dict(self.ITEM, runs=[]), files, "abc")))
        with mock.patch.object(TI, "head_text", lambda p, ref: "import json\n\n\ndef f():\n    import re\n\n\ndef g():\n    return re.I\n"):
            self.assertTrue(any(x.startswith("PROBLEM: worker/x.py: name 're'") for x in TI.pr_facts(self.ITEM, files, "abc")))

    def test_each_pr_is_judged_with_its_own_facts(self):
        import tier as TI
        items = [dict(self.ITEM, id=f"X{n}", runs=[dict(self.ITEM["runs"][0], where=f"https://github.com/o/r/pull/{n}")]) for n in (7, 8)]
        asked = []
        snap = {"state": "open", "draft": False, "head_sha": "abc"}
        with mock.patch.object(TI.Q, "sync"), mock.patch.object(TI.Q, "load", return_value={"items": items}), \
                mock.patch.object(TI, "pr_files", return_value=[{"filename": "worker/x.py", "additions": 1, "deletions": 0, "patch": "+a", "status": "modified"}]), \
                mock.patch.object(TI, "pr_snapshot", return_value=snap), mock.patch.object(TI.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")), \
                mock.patch.object(TI, "pr_facts", side_effect=lambda item, files, ref: [f"fact of {item['id']} at {ref}"]), \
                mock.patch.object(TI.Q, "move", return_value=0), mock.patch.object(TI, "_redo_with_reason", return_value=0), \
                mock.patch.object(TI, "CODE_CONTROLS", TI.CODE_CONTROLS[:1]):
            TI.drain_code("wt", lambda p: asked.append(p) or '{"verdict": "approve", "reason": "ok"}', {"code_controls": [], "code_prs": []})
        self.assertEqual([re.findall(r"fact of (\w+) at abc", p) for p in asked], [[], ["X7"], ["X8"]])   # the control first, without facts
        self.assertIn("ESTABLISHED BY SCRIPT", asked[1])


class ReviewerProbe(unittest.TestCase):
    """router/review/q100-facts: the rule fixed before the calls, and the two prompts it compares."""

    def setUp(self):
        import importlib.util
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec = importlib.util.spec_from_file_location("q100_probe", os.path.join(root, "router", "review", "q100-facts", "probe.py"))
        self.P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.P)

    def verdict(self, a, b, c, drop=0):
        """a, b, c: (refused with today's prompt, refused with the facts), of 26, 14 and 14 cases."""
        cases = [{"run": f"{g}{i}", "group": g} for g, n in (("a", 26), ("b", 14), ("c", 14)) for i in range(n)]
        rows = [{"run": f"{g}{i}", "arm": arm, "verdict": "reject" if i < pair[k] else "approve"}
                for g, n, pair in (("a", 26, a), ("b", 14, b), ("c", 14, c)) for i in range(n) for k, arm in enumerate(("current", "facts"))]
        return self.P.decide(rows[drop:], cases)[0]

    def test_the_rule(self):
        self.assertEqual(self.verdict((10, 5), (12, 9), (1, 2)), "adopt")
        self.assertEqual(self.verdict((10, 6), (12, 12), (1, 1)), "does_not_help")   # less than half gone
        self.assertEqual(self.verdict((6, 3), (12, 12), (1, 1)), "does_not_help")    # half, but only 3 cases
        self.assertEqual(self.verdict((10, 2), (12, 8), (1, 1)), "does_not_help")    # right refusals lost
        self.assertEqual(self.verdict((10, 2), (12, 12), (1, 3)), "does_not_help")   # good changes refused
        self.assertEqual(self.verdict((3, 0), (12, 12), (1, 1)), "noise")
        self.assertEqual(self.verdict((10, 5), (12, 9), (1, 2), drop=1), "invalid")

    def test_the_arms_differ_only_in_the_facts(self):
        case = {"id": "K1", "title": "t", "next": "n", "diff": "--- a/x.py\n+y = 1", "facts": ["worker/y.py:1 def y()"]}
        now, facts = (self.P.prompt(case, a) for a in ("current", "facts"))
        i, j = facts.index("ESTABLISHED BY SCRIPT"), facts.index("DIFF:\n---")
        self.assertEqual(facts[:i] + facts[j:], now)
        self.assertIn("- worker/y.py:1 def y()\n", facts[i:j])


if __name__ == "__main__":
    unittest.main()
