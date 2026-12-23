"""Tests for worker/change_facts.py and its use by the coder job (Q100). Run: python3 -m unittest worker/test_change_facts.py
The cases are drafts from the record, cut down: the run number is where each comes from."""
import json, os, re, subprocess, sys, tempfile, time, unittest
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
    "experiments/run_one.py": "import importlib.util, os, sys\nHERE = os.path.dirname(os.path.abspath(__file__))\n\n\ndef load(name):\n    if HERE not in sys.path:\n        sys.path.insert(0, HERE)\n"
                              "    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))\n    m = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(m)\n    return m\n",
    "experiments/README.md": "Each experiment has PLAN, run and rule. Results name the cost_usd of a run.\n",
    "runner/x.json": "{}\n",
}
EXPERIMENT = "PLAN = 'p'\n\n\ndef run():\n    return {}\n\n\ndef rule(r):\n    return {}\n"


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

    def test_a_name_that_no_longer_means_the_module(self):
        for body in ("for S in [1]:\n    S.bit_length()\n", "S = S.plan(1)\nprint(S.real)\n", "a = [S.bit_length() for S in (1, 2)]\n", "a = (lambda S: S.bit_length())(1)\n",
                     "def g():\n    try:\n        1 / 0\n    except Exception as S:\n        return S.args\n", "def g(v):\n    match v:\n        case {'k': 1, **S}:\n            return S.items()\n",
                     "def init():\n    global S\n    S = 3\n\n\ndef g():\n    return S.bit_length()\n", "try:\n    import shadow_sched as S\nexcept ImportError:\n    pass\nS.due_times(1, 2)\nprint(S.WATCHED)\n"):
            self.assertEqual(self.look({"worker/x.py": "import pr_sync as S\n" + body})[0], [], body)
        # another function's own S says nothing about this one (K27 run 44894368645, G1 run 44818029606)
        other = "import pr_sync as S\n\n\ndef f():\n    return S.gone\n\n\ndef g(S):\n    return S.real\n\n\ndef h():\n    S = 1\n    return S.real\n"
        self.assertEqual([re.findall(r"no '(\w+)'", x) for x in self.look({"worker/x.py": other})[0]], [["gone"]])
        inside = "import pr_sync as S\n\n\nclass A:\n    import shadow_sched as S\n\n    def f(self):\n        return S.%s\n"   # a method does not see its class's names
        self.assertEqual(self.look({"worker/x.py": inside % "WATCHED"})[0], [])
        self.assertIn("worker/pr_sync.py defines no 'due_times'", self.look({"worker/x.py": inside % "due_times"})[0][0])

    def test_names_that_are_made_or_missed_on_purpose(self):
        for body in ("S.FAKE = 1\nprint(S.FAKE)\n", "setattr(S, 'FAKE', 1)\nprint(S.FAKE)\n", "v = S.opt() if hasattr(S, 'opt') else None\n", "v = getattr(S, 'opt', None) and S.opt()\n",
                     "try:\n    S.newer()\nexcept AttributeError:\n    pass\n", "import unittest\nwith unittest.TestCase().assertRaises(AttributeError):\n    S.gone\n",
                     "import unittest\nwith unittest.TestCase().assertRaises(TypeError):\n    S.plan()\n", "import unittest\nunittest.TestCase().assertRaises(TypeError, lambda: S.plan())\n",
                     "from unittest import mock\nwith mock.patch.object(S, 'plan', lambda: 1):\n    S.plan()\n", "S.plan = lambda: 1\nS.plan()\n"):
            self.assertEqual(self.look({"worker/x.py": "import pr_sync as S\n" + body})[0], [], body)
        self.assertIn("defines no 'newer'", self.look({"worker/x.py": "import pr_sync as S\ntry:\n    S.newer()\nexcept Exception:\n    pass\n"})[0][0])   # never works, and hides it

    def test_what_only_a_test_creates_is_missing_without_it(self):
        """K214 run 48639736434: the tests passed, because they put the function that queue_ops lacks into it."""
        new = {"worker/x.py": "import pr_sync as S\n\n\ndef f():\n    return S.ladder(1)\n",
               **self.add("worker/test_worker.py", "\n    def test_b(self):\n        import pr_sync, x\n        with unittest.mock.patch.object(x.S, 'ladder', lambda n: n, create=True):\n"
                                                   "            self.assertEqual(x.f(), 1)\n            self.assertEqual(pr_sync.ladder(1), 1)\n")}
        self.assertEqual([x.split(":")[0] for x in self.look(new)[0]], ["worker/x.py"])

    def test_a_module_with_more_than_one_definition(self):
        for lib in ("def f(a, b):\n    pass\n\n\ndef f(a):\n    pass\n", "def f(a, b):\n    pass\n\n\nf = lambda a: a\n", "import sys\nif sys.platform == 'x':\n    def f(a, b):\n        pass\nelse:\n    def f(a):\n        pass\n",
                    "def f(a):\n    pass\n\n\nif 0:\n    def f(a, b):\n        pass\n", "def f(a, b):\n    pass\n\n\ndef g():\n    global f\n    f = 1\n"):
            self.assertEqual(self.look({"worker/x.py": "from lib import f\nf(1)\n"}, tree=dict(TREE, **{"worker/lib.py": lib}))[0], [], lib)
        for lib in ("globals()['f'] = 1\n", "vars().update(f=1)\n", "locals().update(f=1)\n", "import sys\nsetattr(sys.modules[__name__], 'f', 1)\n", "exec('f = 1')\n", "def __getattr__(k):\n    return 1\n",
                    "from os.path import *\n", "match 1:\n    case f:\n        pass\n", "[f := 1 for _ in [1]]\n", "with open('x') as f:\n    pass\n"):
            self.assertEqual(self.look({"worker/x.py": "from lib import f\nimport lib\nprint(lib.f)\n"}, tree=dict(TREE, **{"worker/lib.py": lib}))[0], [], lib)

    def test_a_package_from_outside_with_the_name_of_a_file(self):
        tree = dict(TREE, **{"tools/numpy.py": "def local():\n    pass\n"})
        with mock.patch.object(F, "installed", lambda n: n == "numpy"):
            self.assertEqual(self.look({"worker/x.py": "import numpy\nnumpy.zeros(3)\n"}, tree=tree)[0], [])

    def test_patching_what_is_not_there(self):
        body = "\n    def test_b(self):\n        import pr_sync\n        with mock.patch.object(pr_sync, 'reconcile'%s):\n            pass\n"
        self.assertIn("defines no 'reconcile'", self.look(self.add("worker/test_worker.py", body % ""))[0][0])
        self.assertEqual(self.look(self.add("worker/test_worker.py", body % ", create=True"))[0], [])

    def test_two_files_of_one_name(self):
        """compose/test_compose.py (1360cc6f2) means distill/optdigits.py by `import optdigits`, though compose/ has one too."""
        tree = dict(TREE, **{"router/shadow_sched.py": "def emit(a):\n    pass\n"})
        body = "\n    def test_b(self):\n        import shadow_sched as S\n        S.%s\n"
        self.assertEqual(self.look(self.add("worker/test_worker.py", body % "emit()"), tree=tree)[0], [])
        self.assertIn("defines no 'nope'", self.look(self.add("worker/test_worker.py", body % "nope()"), tree=tree)[0][0])   # neither has it

    def test_a_test_written_before_the_function(self):
        """transfer/test_cp_fixture.py (487f21d3b): the known answers came first, skipped until the function is there."""
        body = "\n    def test_b(self):\n        import pr_sync\n        if not hasattr(pr_sync, 'later'):\n            self.skipTest('not yet')\n        pr_sync.later(1)\n        pr_sync.never(1)\n"
        p, _ = self.look(self.add("worker/test_worker.py", body))
        self.assertEqual([re.findall(r"no '(\w+)'", x) for x in p], [["never"]])

    def test_a_call_with_an_argument_missing(self):
        p, _ = self.look(self.add("worker/test_worker.py", "\n    def test_b(self):\n        from fulltext import results_text\n        results_text('<p>')\n"))
        self.assertIn("results_text() misses its argument 'max_chars'; it is worker/fulltext.py:5 def results_text(html, max_chars)", p[0])

    def experiment(self, head, body=EXPERIMENT, more=None, tree=TREE):
        """The problems of a new experiment that starts with these lines."""
        return self.look({"experiments/reach.py": head + body, **(more or {})}, test="experiments/test_experiments.py", tree=tree)[0]

    def test_an_experiment_its_runner_cannot_load(self):
        """K319, K324, K347, K354, K358, K366: run_one.py starts a fresh process with experiments/ alone on sys.path; of the 142
        recorded experiment drafts 55 could not be loaded there, and in the tests two of them worked by the order of the files."""
        p = self.experiment("from worker.fulltext import results_text\n\n")
        self.assertEqual(len(p), 1, p)
        self.assertIn("experiments/run_one.py (a fresh process, python3 -I) cannot load it. sys.path holds only experiments/ there", p[0])
        self.assertIn("`import worker.fulltext` (experiments/reach.py:1; it is worker/fulltext.py), `import research_job` (worker/fulltext.py:2; it is worker/research_job.py)", p[0])
        self.assertIn("Put the repository's root and worker/ on sys.path at the top of experiments/reach.py", p[0])   # both at once: the coder has one repair
        self.assertIn("(experiments/reach.py:1; it is runner/proposals/)", self.experiment("from runner.proposals import judge\n")[0])
        self.assertIn("Put runner/proposals/ on sys.path", self.experiment("import judge\n")[0])   # K356

    def test_an_experiment_that_puts_its_folders_on_sys_path(self):
        up = "os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"
        for head in (f"import os, sys\nsys.path.insert(0, os.path.join({up}, 'worker'))\nimport fulltext\n",
                     f"import os, sys\nROOT = {up}\nfor d in ('worker', 'runner/proposals'):\n    if d not in sys.path:\n        sys.path.insert(0, os.path.join(ROOT, d))\nimport fulltext, judge\n",
                     f"import os, sys\nROOT = {up}\nsys.path[:0] = [ROOT, os.path.join(ROOT, 'worker')]\nfrom worker.fulltext import results_text\n",
                     "import sys\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\nsys.path += [str(ROOT / 'runner' / 'proposals')]\nimport judge\n",
                     "import test_experiments\nimport json, numpy\n"):
            self.assertEqual(self.experiment(head), [], head)
        self.assertIn("`import judge`", self.experiment(f"import os, sys\nimport judge\nsys.path.insert(0, os.path.join({up}, 'runner/proposals'))\n")[0])   # too late
        self.assertIn("`import judge`", self.experiment("import sys\nif __name__ == '__main__':\n    sys.path.insert(0, 'runner/proposals')\nimport judge\n")[0])   # not when it is imported
        self.assertIn("`import judge`", self.experiment(f"import os, sys\nsys.path.insert(0, os.path.join({up}, 'worker'))\nimport judge\n")[0])   # another folder

    def test_what_the_text_does_not_settle_is_not_called_a_failure(self):
        """A wrong report costs a good draft its place. The forms are those of the review of 2026-12-23, each run and green."""
        for head in ("import os, sys\nsys.path.insert(0, os.environ['X'])\nimport judge\n", "import os, sys\nHERE = os.path.dirname(__file__)\nsys.path.insert(0, f'{HERE}/../runner/proposals')\nimport judge\n",
                     "import os, sys\nsys.path.insert(0, os.path.join(os.getcwd(), 'runner/proposals'))\nimport judge\n", "import site\nsite.addsitedir('runner/proposals')\nimport judge\n",
                     "from sys import path\npath.insert(0, 'runner/proposals')\nimport judge\n", "import sys as s\np = s.path\np.insert(0, 'runner/proposals')\nimport judge\n",
                     "import runpy\nrunpy.run_path('x.py')\nimport judge\n", "import sys, types\nsys.modules['judge'] = types.ModuleType('judge')\nimport judge\n",
                     "import sys\n\n\ndef add():\n    sys.path.insert(0, 'runner/proposals')\n\n\nadd()\nimport judge\n", "import run_one\nJ = run_one.load('judge')\nimport judge\n",
                     "import os\nos.chdir('runner/proposals')\nimport judge\n", "exec(open('paths.py').read())\nimport judge\n", "import broken\nimport judge\n", "try:\n    import judge\nexcept ImportError:\n    judge = None\n",
                     "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import judge\n", "import contextlib\nwith contextlib.suppress(ImportError):\n    import judge\n",
                     "import shutil, unittest\nif not shutil.which('lean'):\n    raise unittest.SkipTest('no lean')\nimport judge\n", "def later():\n    import judge\n    return judge\n",
                     "if __name__ == '__main__':\n    import judge\n"):
            self.assertEqual(self.experiment(head, tree=dict(TREE, **{"experiments/broken.py": "def x(:\n"})), [], head)

    def test_the_contract_of_an_experiment(self):
        """31 of the 142 recorded drafts lacked PLAN, run or rule, all before the coder was told of them (#627, 2026-12-19)."""
        self.assertEqual(self.experiment("", "PLAN = 'p'\n"), ["experiments/reach.py: experiments/run_one.py refuses it: it defines no run and no rule (experiments/README.md)"])
        self.assertEqual(self.experiment("from run_one import *\n", "PLAN = 'p'\n"), [])   # its names cannot be told
        steps = "\n    def test_all(self):\n        import glob\n        for n in glob.glob('*.py'):\n            if n == 'reach':\n                continue\n"   # K51 run 44975208519
        self.assertEqual(self.experiment("", "PLAN = 'p'\n", more=self.add("experiments/test_experiments.py", steps)), [])
        here = {re.search(r'for k in (\(.*?\)):', open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(F.__file__))), F.RUN_ONE)).read()).group(1)}
        self.assertEqual(here, {str(F.CONTRACT).replace("'", '"')})   # the same three as the real runner's

    def test_a_test_file_that_cannot_be_loaded(self):
        """K148 run 47069250822, K366 run 50364907299. What a test function imports may work by the order of the tests, so it is left alone."""
        old = TREE["experiments/test_experiments.py"]
        p = self.look({"experiments/test_experiments.py": old.replace("sys.path.insert(0, HERE)\n", "sys.path.insert(0, HERE)\nimport judge\n")}, test="experiments/test_experiments.py")[0]
        self.assertIn("experiments/test_experiments.py: python3 -m unittest cannot load it. sys.path holds only the repository's root there", p[0])
        inner = "\n    def test_b(self):\n        sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'runner/proposals'))\n        import judge\n\n    def test_c(self):\n        import judge\n"
        p, f = self.look(self.add("experiments/test_experiments.py", inner), test="experiments/test_experiments.py")
        self.assertEqual((p, [x for x in f if "->" in x]), ([], ["these imports work, because their folder is put on sys.path first: judge -> runner/proposals/judge.py"]))

    def test_a_module_nobody_has(self):
        """K314 run 49980135545: aim_scores was another item's file, not there yet. numpy is imported by a file of the repository."""
        body = "\n    def test_b(self):\n        import numpy\n        import %s\n"
        self.assertIn("`import aim_scores` finds nothing: no file of the repository has that name", self.look(self.add("worker/test_worker.py", body % "aim_scores"))[0][0])
        self.assertIn("`import runner.gone` finds nothing", self.look({"worker/x.py": "import runner.gone\n"})[0][0])
        self.assertIn("`import band` finds nothing", self.look({"worker/x.py": "import band\nout = {}\nout['band'] = band.verdict()\nout.setdefault('band', 1)\n"})[0][0])   # K103: a key, not a stub
        tree = dict(TREE, **{".github/workflows/m.yml": "    run: pip install -q modal mini-swe-agent==2.1\n", "record/requirements-w.txt": "sigstore==4.5.1 --hash=x\n"})
        self.assertEqual(self.look({"worker/x.py": "import modal\nimport minisweagent.run\nimport sigstore\n"}, tree=tree)[0], [])   # modal.yml, 7443f8bdd
        self.assertEqual(self.look({"worker/x.py": "try:\n    X = 1\nexcept ImportError:\n    raise SystemExit('pip install opentimestamps-client==0.8.0')\nimport opentimestamps\n"})[0], [])
        self.assertEqual(self.look(self.add("worker/test_worker.py", body % "json"))[0], [])
        for soft in ("        try:\n            import lief\n        except ImportError:\n            lief = None\n", "        with self.assertRaises(ImportError):\n            import lief\n",
                     "        import importlib.util\n        if importlib.util.find_spec('lief'):\n            import lief\n", "        if sys.platform == 'win32':\n            import lief\n", "        self.skipTest('no lief here')\n        import lief\n",
                     "        import types\n        sys.modules['lief'] = types.ModuleType('x')\n        import lief\n", "        with unittest.mock.patch.dict('sys.modules', {'lief': 1}):\n            pass\n        import lief\n",
                     "        import types\n        for m in [types.ModuleType('lief')]:\n            sys.modules[m.__name__] = m\n        import lief\n",
                     "        d = os.getcwd()\n        open(os.path.join(d, 'lief.py'), 'w').close()\n        sys.path.insert(0, d)\n        import lief\n"):
            self.assertEqual(self.look(self.add("worker/test_worker.py", "\n    def test_b(self):\n" + soft))[0], [], soft)

    def test_what_failed_before_the_change_is_not_its_fault(self):
        tree = dict(TREE, **{"worker/test_worker.py": TREE["worker/test_worker.py"] + "\n    def test_old(self):\n        import judge\n        import pr_sync\n        pr_sync.nope()\n"})
        new = {"worker/test_worker.py": tree["worker/test_worker.py"].replace("import os, sys, unittest", "import os, sys, unittest\nX = 1")}
        self.assertEqual(self.look(new, tree=tree)[0], [])
        top = TREE["experiments/test_experiments.py"].replace("\n\n\nclass", "\nimport judge\n\n\nclass")
        tree = dict(TREE, **{"experiments/test_experiments.py": top, "experiments/reach.py": "import judge\n" + EXPERIMENT})
        for p in ("experiments/test_experiments.py", "experiments/reach.py"):   # neither could be loaded before
            self.assertEqual(self.look({p: tree[p] + "\n\nX = 1\n"}, tree=tree, test="experiments/test_experiments.py")[0], [], p)
            self.assertEqual(len(self.look({p: tree[p] + "\n\nimport shadow_sched\n"}, tree=tree, test="experiments/test_experiments.py")[0]), 1, p)

    def test_a_path_out_of_the_repository(self):
        """K396 run 51130592591: one dirname too many; the tests passed because they never read the file."""
        src = "import os\n" + EXPERIMENT + "\n\ndef f():\n    here = os.path.dirname(os.path.abspath(__file__))\n    root = %s\n    return os.path.join(root, 'runner', 'x.json')\n"
        bad = self.look({"experiments/e.py": src % "os.path.dirname(os.path.dirname(here))"}, test="experiments/test_experiments.py")[0]
        self.assertTrue(any("'../runner/x.json' seen from the repository's root, so outside it; without the step out it is runner/x.json" in x for x in bad), bad)
        gone = self.look({"experiments/e.py": (src % "os.path.dirname(os.path.dirname(here))").replace("x.json", "made-elsewhere.json")}, test="experiments/test_experiments.py")[0]
        self.assertTrue(any("without the step out it is runner/made-elsewhere.json" in x for x in gone), gone)   # K396: the file is on another branch, its folder is here
        self.assertEqual(self.look({"experiments/e.py": src % "os.path.dirname(here)"}, test="experiments/test_experiments.py")[0], [])
        lib = "from pathlib import Path\nROOT = Path(__file__).resolve().parents[%d]\nX = ROOT / 'runner' / 'x.json'\n" + EXPERIMENT
        self.assertTrue(self.look({"experiments/e.py": lib % 2}, test="experiments/test_experiments.py")[0])
        self.assertEqual(self.look({"experiments/e.py": lib % 1}, test="experiments/test_experiments.py")[0], [])
        away = "import os\nX = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'etc')\n" + EXPERIMENT   # meant to be outside, or a test of that
        self.assertEqual(self.look({"experiments/e.py": away}, test="experiments/test_experiments.py")[0], [])
        t = time.time()
        self.look({"experiments/e.py": lib % 30000000}, test="experiments/test_experiments.py")
        self.assertLess(time.time() - t, 5)

    def test_the_facts_a_judge_gets(self):
        new = {"experiments/e.py": "import os, sys\nROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\nsys.path[:0] = [ROOT, os.path.join(ROOT, 'runner/proposals')]\nimport judge\nfrom router.analysis.variance import spread\n\n\n"
                                   "def run(rs):\n    out = {'made_here': 1}\n    return [r['beats_bar'] + r['_front'] + r.get('cost_usd') + r['asked_for'] + out['made_here'] + spread(1) for r in judge.front(rs)]\n\n\nPLAN, rule = 'p', len\n"}
        p, f = self.look(new, test="experiments/test_experiments.py", item={"next": "Count with runner/proposals/judge.py; the key is asked_for. Not worker/gone.py."})
        text = "\n".join(f)
        self.assertEqual(p, [])
        self.assertIn("runner/proposals/judge.py:1 def front(rs)", f)
        self.assertIn("the item names runner/proposals/judge.py, whose functions are: front(rs)", f)
        many = dict(TREE, **{"worker/many.py": "".join(f"def {k}():\n    pass\n\n\n" for k in "zyxabc") + "for i in ():\n    pass\n"})
        self.assertIn("whose functions are: z(), y(), x(), a(), b(), c()", self.look({"worker/x.py": "Q = 1\n"}, tree=many, item={"next": "Use worker/many.py."})[1][0])   # in the file's order, always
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


class FactsAgainstARun(unittest.TestCase):
    """GPT's review of 2026-12-23: tests that pass when they are run, and what look() says of them."""
    HEAD = "import os, unittest\nfrom pathlib import Path\n\n\nclass T(unittest.TestCase):\n    def test(self):\n"
    BASE = {"worker/os.py": "def local():\n    return 1\n", "worker/x.py": "X = 1\n\n\ndef f(a):\n    return a\n", "data/record.txt": "in\n"}

    def both(self, body, path="worker/test_n.py"):
        """(the unittest's exit code, what look() found)"""
        with tempfile.TemporaryDirectory() as top:
            d = os.path.join(top, "checkout")
            os.makedirs(d); os.makedirs(os.path.join(top, "data"))
            with open(os.path.join(top, "data", "record.txt"), "w") as f:
                f.write("external\n")
            repo(d, self.BASE)
            src = self.HEAD + "".join(f"        {x}\n" for x in body.split("\n"))
            found, _ = F.look(d, {path: ""}, {path: src}, {"title": "t", "next": "n", "code": {"files": [], "test": path}})
            with open(os.path.join(d, path), "w") as f:
                f.write(src)
            return subprocess.run([sys.executable, "-m", "unittest", path[:-3].replace("/", ".")], cwd=d, capture_output=True).returncode, found

    def test_code_that_runs_is_not_named(self):
        for name, body in {"the standard library's os, beside a file worker/os.py": "import os\nself.assertTrue(os.getcwd())",
                           "filled through __dict__": "from worker import x\nx.__dict__.update(extra=lambda: 2)\nself.assertEqual(x.extra(), 2)",
                           "filled through vars()": "from worker import x\nvars(x)['extra'] = 2\nself.assertEqual(x.extra, 2)",
                           "filled by a loop": "from worker import x\nfor k in ('one', 'two'):\n    setattr(x, k, 2)\nself.assertEqual(x.one, x.two)"}.items():
            self.assertEqual(self.both(body), (0, []), name)

    def test_what_fails_is_still_named(self):
        for body, word in (("from worker import x\nself.assertEqual(x.extra(), 2)", "defines no 'extra'"), ("from worker import x\nself.assertEqual(x.f(), 2)", "misses its argument 'a'"),
                           ("from worker import x\nsetattr(x, 'one', 2)\nself.assertEqual(x.two, 2)", "defines no 'two'")):   # a name that is spelled out does not excuse another
            rc, found = self.both(body)
            self.assertEqual((rc, len(found)), (1, 1), body); self.assertIn(word, found[0])

    def test_a_path_out_of_the_checkout_is_a_suspicion(self):
        """Both of these mean what they say, so a path is named once, to be corrected or left (code_job.LOOKED), and refuses nothing."""
        for body in ("p = Path(__file__).resolve().parents[2] / 'data' / 'record.txt'\nself.assertEqual(p.read_text(), 'external\\n')",
                     "p = Path(__file__).resolve().parents[2] / 'worker' / 'x.py'\nself.assertFalse(p.exists())"):
            rc, found = self.both(body)
            self.assertEqual((rc, len(found)), (0, 1), found); self.assertIn("seen from the repository's root, so outside it", found[0])


class FactsInTheCoderJob(unittest.TestCase):
    """draft() with the models stubbed: problems go to the coder once more; facts, when shown, go above the diff they belong to."""
    FILES = {"worker/x.py": "x = 1\n", "worker/test_worker.py": "# t\n"}

    def draft(self, replies, found, verdicts=("approve",), item=None, test="worker/test_worker.py", show=True):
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
                    mock.patch.object(C, "SHOW_FACTS", show), \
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
        self.assertEqual((r["facts"], r["looked"]), (["worker/y.py:3 def z()"], [1, 0]))

    def test_a_finding_that_stays_refuses_nothing(self):
        """GPT's review of 2026-12-23: working code was named here, and a finding left after the repair ended the attempt. Of the 85 drafts
        with one on record, the tests, the dry run, the reviewer or the tier had refused every one without it."""
        import code_job as C
        found = lambda root, files, new, item: ((["worker/x.py:1: worker/y.py defines no 'z'"], []) if "bad" in new["worker/x.py"] else ([], []))
        r, asked = self.draft([self.reply("bad"), self.reply("bad2")], found)
        self.assertEqual([p for p, _ in asked], ["coder", "coder", "judge"])   # told once, then judged like any other
        self.assertIn(C.LOOKED + "\nworker/x.py:1: worker/y.py defines no 'z'", asked[1][1])
        self.assertIn("x = 'bad'", r["proposal"]["edits"][0]["new"])        # the repair was no better: the first draft stays
        self.assertEqual((r["looked"], r["found"], r["static"], r["refused_edits"]), ([1, 1], ["worker/x.py:1: worker/y.py defines no 'z'"], [], None))
        self.assertIn(C.OPEN + "worker/x.py:1: worker/y.py defines no 'z'", asked[2][1]); self.assertNotIn(C.CHECKED, asked[2][1])   # with SHOW_FACTS on: as a doubt, not a fact
        # a script check still refuses, also beside a finding, and what was refused stays on record
        test_only = "<<<<<<< SEARCH worker/test_worker.py\n# t\n=======\n# t2\n>>>>>>> REPLACE\nNOTE: n"
        r, asked = self.draft([test_only, test_only], lambda *a: (["f"], []))
        self.assertEqual(([p for p, _ in asked], r["proposal"]["edits"]), (["coder", "coder"], []))
        self.assertIn("# t2", r["refused_edits"][0]["new"])
        self.assertLess(asked[1][1].index("change only the test file"), asked[1][1].index(C.LOOKED))
        # a repair that a script check refuses never takes the place of a draft that only has findings
        two = lambda root, files, new, item: (["f1", "f2"] if "bad" in new["worker/x.py"] else [], [])
        r, asked = self.draft([self.reply("bad"), test_only], two)   # one problem against two findings: fewer in number, and worse
        self.assertEqual(([p for p, _ in asked], len(r["proposal"]["edits"]), r["looked"]), (["coder", "coder", "judge"], 2, [2, 2]))

    def test_a_finding_in_the_repair_after_a_review(self):
        found = lambda root, files, new, item: ((["f1", "f2"] if "worse" in new["worker/x.py"] else ["f1"]) if "bad" in new["worker/x.py"] else [], [])
        for last, want, coder in (("good", "good", 3), ("bad", "bad", 3), ("bad worse", "bad", 3)):   # mended; as before; worse than before
            r, asked = self.draft([self.reply("first"), self.reply("bad"), self.reply(last)], found, verdicts=("reject", "approve"))
            self.assertEqual([p for p, _ in asked], ["coder", "judge", "coder", "coder", "judge"], last)
            self.assertIn(f"x = '{want}'", r["proposal"]["edits"][0]["new"], last)
            self.assertEqual((r["review"]["verdict"], r["looked"]), ("approve", None))   # the first draft had none: not a case of the check
        self.assertEqual((r["review_repair"][0]["found"], r["review_repair"][0]["script_repair"]["found"]), (["f1"], ["f1", "f2"]))

    def test_not_looked_up_is_not_none_found(self):
        """GPT's review of #715 (2026-12-23): a fault of the script on the last draft was recorded as "none left"."""
        def found(root, files, new, item):
            if "bad" not in new["worker/x.py"]:
                raise RuntimeError("x")
            return ["f1"], []
        with mock.patch("sys.stderr"):
            r, asked = self.draft([self.reply("bad"), self.reply("good")], found)
        self.assertEqual((r["looked"], r["found"], r["facts"]), ([1, None], None, None))
        self.assertIn("x = 'good'", r["proposal"]["edits"][0]["new"])
        # review 2026-12-23: a repair that does not parse was "looked up", with nothing found
        import code_job as C
        look = lambda before, after: C.look({"worker/x.py": before}, {"worker/x.py": after}, {})
        self.assertEqual(look("x = 1\n", "x = = 1\n"), ([], None))
        self.assertIsNotNone(look("x = = 1\n", "x = = 1\n")[1])   # broken before and not touched: not this change's

    def test_the_record_of_a_change_keeps_what_was_left(self):
        import code_job as C
        tree = {"worker/x.py": "x = 1\n", "worker/test_x.py": "# t\n"}
        item = {"id": "K1", "code": {"files": ["worker/x.py"], "test": "worker/test_x.py"}, "touches": ["worker/x.py"]}
        edits = lambda v: [{"path": "worker/x.py", "old": "x = 1", "new": f"x = {v}"}]
        for chosen, want in (("first", ["a look-up still suggests: one"]), ("second", ["a look-up still suggests: two"])):
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out, mock.patch("builtins.print"):
                json.dump({"item": item, "files": tree, "test": "worker/test_x.py"}, open(os.path.join(out, "bundle.json"), "w"))
                json.dump({"proposal": {"edits": edits(2)}, "review": {"verdict": "approve"}, "found": ["one"], "looked": [2, 1],
                           "alt": {"proposal": {"edits": edits(3)}, "review": {"verdict": "approve"}, "found": ["two"]}}, open(os.path.join(out, "draft.json"), "w"))
                json.dump({"passed": True, "chosen": chosen, "runs": []}, open(os.path.join(out, "test.json"), "w"))
                C.apply(repo(d, tree), out)
                res = json.load(open(os.path.join(out, "result.json")))
            self.assertEqual((res["result"], res["why"][1:], res["looked"]), ("pr", want, [2, 1]))

    def test_each_review_gets_the_facts_of_its_own_draft(self):
        """After a refusal the coder repairs the draft: the second review must not read what was found on the first."""
        found = lambda root, files, new, item: ([], [f"seen {new['worker/x.py'].strip()}"])
        r, asked = self.draft([self.reply("first"), self.reply("second")], found, verdicts=("reject", "approve"))
        judged = [q for p, q in asked if p == "judge"]
        self.assertEqual([re.findall(r"- (seen .*)", q) for q in judged], [["seen x = 'first'"], ["seen x = 'second'"]])
        self.assertEqual((r["facts"], r["looked"]), (["seen x = 'second'"], None))
        self.assertFalse(any("ESTABLISHED" in q for p, q in asked if p == "coder"))

    def test_until_the_test_says_adopt_the_reviewer_reads_what_it_always_read(self):
        import code_job as C
        self.assertIs(C.SHOW_FACTS, False)
        r, asked = self.draft([self.reply("good")], lambda *a: ([], ["worker/y.py:3 def z()"]), show=False)
        self.assertNotIn("ESTABLISHED", asked[-1][1])
        self.assertEqual(r["facts"], ["worker/y.py:3 def z()"])   # kept on record all the same

    def test_an_experiment_whose_item_asks_for_a_test(self):
        """K354, K366: "add a test in experiments/test_experiments.py", and the draft had none; the refusal ended the attempt."""
        import code_job as C
        new = "<<<<<<< SEARCH experiments/e.py\n=======\nPLAN = 'p'\n>>>>>>> REPLACE\nNOTE: n"
        for ask, coder_calls in (("Create experiments/e.py. Add a test that rule() says holds.", 2), ("Create experiments/e.py with PLAN, run and rule.", 1)):
            with mock.patch.object(FactsInTheCoderJob, "FILES", {"experiments/e.py": "", "experiments/test_experiments.py": "# t\n"}):
                r, asked = self.draft([new, new], lambda *a: ([], []), item={"next": ask}, test="experiments/test_experiments.py")
            self.assertEqual([p for p, _ in asked if p == "coder"], ["coder"] * coder_calls, ask)
            self.assertEqual(any("the edits add no test" in q for _, q in asked), coder_calls == 2)
        for ask in ("Test in experiments/test_experiments.py: rule() is invalid on {}", "In experiments/test_experiments.py add a test that rule() holds", "Do the whole item, with a test",
                    "Add to experiments/test_experiments.py a test that calls rule()", "Add one synthetic test per verdict"):
            self.assertTrue(C.ASKS_TEST.search(ask), ask)
        for ask in ("Measure the latest contest results", "Add test accuracy to the result row", "add a column for the paired sign test", "Do not add a test", "adds test-set scores",
                    "then the repo's contract test failed (experiments/test_experiments.py requires PLAN, run() and rule())", "The existing tests must still pass"):
            self.assertFalse(C.ASKS_TEST.search(ask), ask)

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
            json.dump({"proposal": {"edits": edits}, "review": {"verdict": "approve"}, "looked": [2, 0]}, open(os.path.join(out, "draft.json"), "w"))
            with mock.patch.object(C, "CI_TESTS", []), mock.patch("builtins.print"):
                C.test(d, out)
                t = json.load(open(os.path.join(out, "test.json")))
                left = open(os.path.join(d, "worker/x.py")).read(), os.path.exists(os.path.join(d, "worker/new.py"))
                with tempfile.TemporaryDirectory() as fresh:   # the land job starts from a checkout of its own
                    C.apply(repo(fresh, tree), out)
            return t, json.load(open(os.path.join(out, "result.json"))), left

    def test_a_fault_of_the_place_is_not_the_changes(self):
        t, res, left = self.run_job("        self.assertTrue(1)\n")
        self.assertEqual(t["main_fails"], ["worker/test_x.py"])
        self.assertEqual((res["result"], left), ("failed_call", ("x = 1\n", False)))
        self.assertIn("worker/test_x.py fail without the change too", res["why"][0])
        with tempfile.TemporaryDirectory() as d:   # what the queue keeps of the run
            json.dump(res, open(os.path.join(d, "result.json"), "w"))
            subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "note.py"), os.path.join(d, "note.json"),
                            "no accepted edit", "", "RUN", os.path.join(d, "result.json")], check=True, capture_output=True)
            self.assertEqual(json.load(open(os.path.join(d, "note.json")))["looked"], [2, 0])
        import transitions
        self.assertEqual(transitions.classify(res, True, "none"), "failed")   # counted, so a broken main cannot be retried for ever

    def test_a_fault_of_the_change_is(self):
        tree = {"worker/x.py": "x = 1\n", "worker/test_x.py": "import unittest\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n        pass\n"}
        t, res, _ = self.run_job("        self.assertTrue(0)\n", tree)
        self.assertEqual((t["main_fails"], res["result"]), ([], "tests_failed"))

    def test_main_red_for_another_reason_is_no_excuse(self):
        head = "import unittest\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n        pass\n"
        tree = {"worker/x.py": "x = 1\n", "worker/test_x.py": head + "\n    def test_old(self):\n        self.assertTrue(0)\n"}
        t, res, _ = self.run_job("        self.assertTrue(0)\n", tree)   # test_old fails on main; test_a only with the change
        self.assertEqual((t["main_fails"], res["result"]), ([], "tests_failed"))
        # the failure of main fills the kept end of the output, and the change's own is cut off
        long = dict(tree, **{"worker/test_x.py": head + "\n    def test_z(self):\n        raise OSError('e' * 3000)\n"})
        self.assertEqual(self.run_job("        1 / 0\n", long)[0]["main_fails"], [])
        # the same test, red on main for a value and with the change for a syntax error
        same = {"worker/x.py": "x = 1\n", "worker/test_x.py": "import os, sys, unittest\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n\n\nclass A(unittest.TestCase):\n"
                                                              "    def test_a(self):\n        import x\n        self.assertEqual(x.x, 5)\n        pass\n"}
        self.assertEqual(self.run_job("        pass\n        pass\n", same)[0]["main_fails"], [])   # x is 2 with the change: another message
        same["worker/test_x.py"] = same["worker/test_x.py"].replace("self.assertEqual(x.x, 5)", "self.assertTrue(x.x > 5)")
        self.assertEqual(self.run_job("        pass\n        pass\n", same)[0]["main_fails"], ["worker/test_x.py"])   # False is not true, both times

    def test_two_errors_read_the_same_only_if_they_are(self):
        """GPT's review of 2026-12-23: 'x' * 600 + ' BASELINE' and 'x' * 600 + ' DRAFT REGRESSION' were cut to the same 400 characters."""
        import code_job as C
        head = "import unittest\n\n\nclass A(unittest.TestCase):\n"
        tree = lambda body: {"worker/x.py": "x = 1\n", "worker/test_x.py": head + "    def test_a(self):\n" + body + "        pass\n"}
        self.assertEqual(self.run_job("        pass\n", tree("        raise ValueError('x' * 600 + open('worker/x.py').read())\n"))[0]["main_fails"], [])   # the change makes it x = 2
        t, res, _ = self.run_job("        pass\n", tree("        raise ValueError('x' * 600)\n"))
        self.assertEqual(t["main_fails"], ["worker/test_x.py"]); self.assertIn("not settled whose fault: worker/test_x.py", res["why"][0])
        self.assertEqual(self.run_job("        pass\n", tree("        raise ValueError('config:\\n    ' + open('worker/x.py').read())\n"))[0]["main_fails"], [])   # the part that differs is indented
        block = lambda k, text="ValueError: e": f"{'=' * 70}\nERROR: test_{k} (m.A.test_{k})\n{'-' * 70}\nTraceback (most recent call last):\n  File \"/a/b.py\", line {k}, in t\n    f(\n    ^^\n{text}\n\n"
        out = lambda n, says, text="ValueError: e": "".join(block(k, text) for k in range(n)) + f"{'-' * 70}\nRan {n} tests in 0.1s\n\n" + says
        text = lambda o: [x.rsplit(" [", 1)[0] for x in C.failures(o)]
        self.assertEqual(text(out(2, "FAILED (errors=2)")), ["ERROR: test_0 (m.A.test_0): ValueError: e", "ERROR: test_1 (m.A.test_1): ValueError: e"])
        self.assertEqual(text(out(1, "FAILED (failures=1, expected failures=2)")), ["ERROR: test_0 (m.A.test_0): ValueError: e"])
        self.assertEqual(C.failures(out(1, "FAILED (errors=1)")), C.failures(out(1, "FAILED (errors=1)").replace("line 0,", "line 77,")))   # the change moved the line
        for text, says, n in ((out(2, "FAILED (failures=1, errors=2)"), "one of three is not shown", 3), (out(2, "Killed"), "it ended before it counted", 3), (out(101, "FAILED (errors=101)"), "too many to keep", 101)):
            got = C.failures(text)
            self.assertEqual((got[-1], len(got)), (C.NOT_ALL, n), says)
        self.assertEqual(C.failures("Killed"), [])
        a, b = (C.failures(out(1, "FAILED (errors=1)", "ValueError: " + "x" * 600 + w))[0] for w in (" BASELINE", " DRAFT"))
        self.assertNotEqual(a, b); self.assertLessEqual(len(a), 400); self.assertEqual(a[:300], b[:300])
        with tempfile.TemporaryDirectory() as d:
            repo(d, {"worker/test_x.py": "# t\n"})
            with mock.patch.object(C.subprocess, "run", side_effect=AssertionError("nothing to compare")):
                self.assertEqual(C.main_fails(d, {"files": {}}, [{"test": "worker/test_x.py", "rc": 1, "failed": ["ERROR: a", C.NOT_ALL]}]), [])

    def test_the_same_words_from_another_place_are_another_error(self):
        """Review of 2026-12-23: four pairs that read the same. Each line: the test on main, and with the change; both fail."""
        head = "import os, sys, unittest\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport x\n\n\nclass A(unittest.TestCase):\n    def test_a(self):\n"
        for name, body, same in (("the next line fails", "        self.assertTrue(x.x == 2)\n        self.assertTrue(x.x == 5)\n", False),
                                 ("three cases instead of one", "        for k in range(3):\n            with self.subTest():\n                self.assertFalse(k < x.x + (x.x == 2))\n", False),
                                 ("only the spaces differ", "        raise ValueError('a' + ' ' * x.x + 'b')\n", False),
                                 ("the same line, the same words", "        self.assertTrue(x.x > 5)\n", True)):
            tree = {"worker/x.py": "x = 1\n", "worker/test_x.py": head + body + "        pass\n"}
            self.assertEqual(self.run_job("        pass\n        pass\n", tree)[0]["main_fails"], ["worker/test_x.py"] if same else [], name)

    def test_a_test_that_hangs_on_main_costs_nothing(self):
        import code_job as C
        real = subprocess.run

        def run(cmd, *a, **k):
            if "unittest" in cmd and k.get("timeout") != 600:   # the run without the change
                raise subprocess.TimeoutExpired(cmd, 300)
            return real(cmd, *a, **k)
        with mock.patch.object(C.subprocess, "run", run):
            t, res, _ = self.run_job("        self.assertTrue(1)\n")
        self.assertEqual((t["main_fails"], res["result"]), ([], "tests_failed"))
        with mock.patch.object(C, "TEST_S", 30):   # no time left in the job for it
            t, res, _ = self.run_job("        self.assertTrue(1)\n")
        self.assertEqual((t.get("main_fails"), res["result"]), (None, "tests_failed"))
        with mock.patch.object(C, "main_fails", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt), tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
            json.dump({"files": {"a.py": ""}, "test": "a.py"}, open(os.path.join(out, "bundle.json"), "w"))
            json.dump({"proposal": {}}, open(os.path.join(out, "draft.json"), "w"))
            try:
                C.test(d, out)
            finally:
                self.assertFalse(json.load(open(os.path.join(out, "test.json")))["passed"])   # the record was there before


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
