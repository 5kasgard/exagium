"""fetch(): an expired TLS certificate falls back to an unverified fetch, and only the sha256 pin decides. Offline."""
import base64, hashlib, io, json, os, runpy, shutil, ssl, struct, subprocess, sys, tempfile, unittest, urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import tasks  # noqa: E402
import meter  # noqa: E402
from test_cp_fixture import CPPredict, CPBytes, TrainCP, table  # noqa: E402,F401  Q54 steps a and b: run with this file in CI
from test_tree import OwnPrograms, Tree, TreeInC  # noqa: E402,F401  PLAN.md, step 3
from test_tm_fixture import TMPredict, TMBytes  # noqa: E402,F401  K479 (Q54 Tsetlin a): run with this file in CI

GOOD = b"pinned bytes\n"


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener(payload):
    calls = []

    def urlopen(url, timeout=None, context=None):
        calls.append(context)
        if context is None:
            raise urllib.error.URLError(ssl.SSLCertVerificationError("certificate has expired"))
        return Resp(payload)
    return urlopen, calls


class Fetch(unittest.TestCase):
    def run_fetch(self, payload):
        src = {"x.data": ("https://example.invalid/x.data", hashlib.sha256(GOOD).hexdigest())}
        urlopen, calls = opener(payload)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(tasks.SOURCES, src, clear=True), \
                mock.patch.object(tasks.urllib.request, "urlopen", urlopen):
            return tasks.fetch("x.data", d), calls

    def test_expired_cert_good_bytes_accepted(self):
        path, calls = self.run_fetch(GOOD)
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(calls[1])

    def test_expired_cert_wrong_bytes_refused(self):
        with self.assertRaises(SystemExit):
            self.run_fetch(b"tampered\n")

    def test_other_errors_still_raise(self):
        def urlopen(url, timeout=None, context=None):
            raise urllib.error.URLError("no route to host")
        src = {"x.data": ("https://example.invalid/x.data", hashlib.sha256(GOOD).hexdigest())}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(tasks.SOURCES, src, clear=True), \
                mock.patch.object(tasks.urllib.request, "urlopen", urlopen), self.assertRaises(urllib.error.URLError):
            tasks.fetch("x.data", d)


class MeterTimeout(unittest.TestCase):
    def sleep(self, seconds):
        return meter.wall_ns(shutil.which("sleep"), str(seconds), "0", 0, sorted(os.sched_getaffinity(0))[-1])

    def test_a_run_that_hangs_is_stopped(self):
        with mock.patch.object(meter, "TIMEOUT_S", 0.2), self.assertRaises(subprocess.TimeoutExpired):
            self.sleep(30)

    def test_the_wait_does_not_poll(self):
        """With a timeout, Popen.wait and subprocess.run look, sleep 1, 2, 4, ... ms and look again: every time lands on one of those steps
        (2026-11-20 to 2026-12-25). Not measured here: a shared test machine is too noisy."""
        seen, cpus = [], os.sched_getaffinity(0)

        class Run:
            def __init__(self, *a, **k):
                seen.append((os.sched_getaffinity(0), sorted(k)))

            def wait(self, timeout=None):
                seen.append(timeout)
                return 0
        with mock.patch.object(meter.subprocess, "Popen", Run), mock.patch.object(meter.subprocess, "run", side_effect=AssertionError):
            self.assertGreater(meter.wall_ns("prog", "w", "x", 0, max(cpus)), 0)
        self.assertEqual(seen, [({max(cpus)}, ["stdout"]), None])   # pinned as it starts, with no preexec_fn; then a wait without a timeout
        self.assertEqual(os.sched_getaffinity(0), cpus)             # and the meter itself is free again

    def test_a_run_that_fails_is_an_error(self):
        with self.assertRaises(RuntimeError):
            meter.wall_ns(shutil.which("false"), "", "", 0, sorted(os.sched_getaffinity(0))[-1])

    def test_main_timeout_exits_3(self):
        import json, runpy, subprocess
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t:
            task = os.path.join(t, "task")
            wdir = os.path.join(t, "w")
            os.mkdir(task)
            os.mkdir(wdir)
            Path(task, "card.json").write_text(json.dumps({"task": "t", "d": 1, "n_eval": 1}))
            Path(task, "eval.x").write_bytes(b"\x00")
            Path(task, "eval.y").write_bytes(b"\x00")
            Path(task, "train.y").write_bytes(b"\x00")
            Path(wdir, "fam-s1.bin").write_bytes(b"\x00")
            Path(wdir, "fam-s1.json").write_text("{}")
            out = os.path.join(t, "out.json")

            def boom(*a, **k):
                raise subprocess.TimeoutExpired("prog", 1)
            with mock.patch.object(subprocess, "run", boom), \
                    mock.patch.object(sys, "argv", ["meter.py", task, wdir, out]):
                with self.assertRaises(SystemExit) as cm:
                    runpy.run_path(meter.__file__, run_name="__main__")
            self.assertEqual(cm.exception.code, 3)


class CPExports(unittest.TestCase):
    """families exports the CP predictor and serializer; the predictor's lowest-class rule holds with a default."""

    def test_families_export_cp_and_header_magic(self):
        import families
        self.assertTrue(callable(getattr(families, "cp_predict", None)))
        self.assertTrue(callable(getattr(families, "cp_bytes", None)))
        b = families.cp_bytes({"bits": [(0, 0, 1)], "rules": [[[0], 1]], "C": 2, "default": 0}, 1)
        self.assertEqual(int.from_bytes(b[:4], "little"), 0x43505244)

    def test_lowest_class_wins_even_when_it_equals_default(self):
        import families
        import numpy as np
        m = {"bits": [(0, 0, 1)], "rules": [[[0], 1], [[0], 2]], "C": 2, "default": 0}
        X = np.array([[0], [1], [0], [1]])
        self.assertEqual([int(v) for v in families.cp_predict(m, X)], [0, 0, 0, 0])


class TrainCPPair(unittest.TestCase):
    def test_only_two_bits_together_decide(self):
        import families
        import numpy as np
        rows = [((1, 1), 1, 5), ((0, 0), 0, 5), ((0, 1), 0, 5), ((1, 0), 0, 5)]   # class 1 only when both bits are on
        card, X, y = table(rows, ["ordinal"] * 2)
        m = families.train_cp(card, X, y, 0)
        self.assertEqual(len(m["rules"]), 1)
        self.assertEqual(len(m["rules"][0][0]), 2)
        self.assertEqual(float((np.asarray(families.cp_predict(m, X)) == y).mean()), 1.0)


@unittest.skipUnless(shutil.which("gcc"), "needs gcc")
class CPInC(unittest.TestCase):
    """infer_cp.c answers like cp_predict, item for item, and refuses what it does not run."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.exe = os.path.join(cls.tmp.name, "infer_cp")
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer_cp.c")
        gcc = ["gcc", "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
        subprocess.run(gcc + ["-o", cls.exe, src], check=True)
        cls.checked, san = cls.exe + "-checked", ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
        hello = os.path.join(cls.tmp.name, "hello.c")
        with open(hello, "w") as f:
            f.write("int main(void) { return 0; }\n")
        try:                                                        # a compiler without the sanitizers still runs the plain checks
            subprocess.run(["gcc", *san, "-o", hello + ".out", hello], check=True, capture_output=True)
            subprocess.run([hello + ".out"], check=True, capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            san = []
        subprocess.run(gcc + san + ["-o", cls.checked, src], check=True)

    def run_c(self, blob, X, exe=None):
        w, x = os.path.join(self.tmp.name, "w.bin"), os.path.join(self.tmp.name, "x.bin")
        with open(w, "wb") as f, open(x, "wb") as g:
            f.write(blob); g.write(X.tobytes())
        r = subprocess.run([exe or self.exe, w, x, str(len(X))], capture_output=True, timeout=60,
                           env=dict(os.environ, ASAN_OPTIONS="detect_leaks=0"))   # the program ends without freeing
        return r.returncode, list(r.stdout)

    def test_same_answers_as_numpy(self):
        import families
        import numpy as np
        rng = np.random.default_rng(3)
        X = rng.integers(0, 256, (400, 5), dtype=np.uint8)
        X[:, 3:] %= 4
        seen = set()
        for _ in range(60):
            cols = [int(j) for j in rng.integers(0, 5, 7)]
            bits = [(j, int(rng.integers(2)), int(rng.choice([0, 255, rng.integers(256)] if j < 3 else [0, 1, 2, 3]))) for j in cols]
            C = int(rng.integers(2, 6))
            rules = [[sorted({int(v) for v in rng.integers(0, 7, rng.integers(1, 3))}), 7 + int(rng.integers(C))] for _ in range(rng.integers(0, 12))]
            m = dict(bits=bits, rules=rules, C=C, default=int(rng.integers(C)))
            want = [int(v) for v in families.cp_predict(m, X)]
            self.assertEqual(self.run_c(families.cp_bytes(m, 5), X), (0, want))
            seen.add(len(set(want)))
        self.assertGreater(max(seen), 2)                            # not only models that say one class

    def test_refuses_what_it_does_not_run(self):
        import families
        import numpy as np
        X = np.zeros((2, 3), dtype=np.uint8)
        bits = [(0, 0, 1), (1, 1, 2)]                               # atoms 0 and 1; classes are atoms 2 and 3
        run = lambda blob: self.run_c(blob, X, self.checked)       # a read outside the file ends with another code than 3
        model = lambda rules, bits=bits: families.cp_bytes(dict(bits=bits, rules=rules, C=2, default=0), 3)
        ok = model([[[0, 1], 3]])
        self.assertEqual(run(ok), (0, [0, 0]))
        for body, head in ([], 2), ([0, 1, 1], 2), ([0], 4), ([2], 3):   # empty, three atoms, a derived head, a class atom in the body
            self.assertEqual(run(model([[body, head]])), (3, []))
        self.assertEqual(run(model([[[1], 1]], bits[:1])), (3, []))   # a class atom whose words would read as a valid bit
        self.assertEqual(run(ok[:-4]), (3, []))
        self.assertEqual(run(model([[[0, 1], 2]])[:-4]), (3, []))     # a rule for class 0 is read at once, its last atom is missing
        self.assertEqual(run(ok + struct.pack("<i", 0)), (3, []))
        self.assertEqual(run(ok[:16] + struct.pack("<i", 2) + ok[20:]), (3, []))   # says two rules and holds one
        self.assertEqual(self.run_c(ok, X)[0], 0)

    def test_the_harness_trains_each_size(self):
        """families.py TASK cp32|cp512 SEED OUT: the size is the cap, and the C program gives the predictions it saved."""
        import families
        import numpy as np
        rng = np.random.default_rng(5)
        X = rng.integers(0, 60, (3000, 2), dtype=np.uint8)
        y = (rng.permutation(60)[X[:, 0]] < 25).astype(np.uint8)    # 25 values of column 0, and 25 more of column 1, are class 1
        y |= (rng.permutation(60)[X[:, 1]] < 25).astype(np.uint8)
        with tempfile.TemporaryDirectory() as t:
            for name, a in ("train.x", X), ("train.y", y), ("eval.x", X[:500]), ("eval.y", y[:500]):
                a.tofile(os.path.join(t, name))
            with open(os.path.join(t, "card.json"), "w") as f:
                json.dump(dict(task="t", d=2, n_classes=2, types=["categorical"] * 2), f)
            log = {}
            for fam in "cp32", "cp512":
                out = os.path.join(t, fam)
                r = subprocess.run([sys.executable, families.__file__, t, fam, "1", out], capture_output=True, text=True, check=True, timeout=120)
                log[fam] = json.loads(r.stdout)
                with open(out, "rb") as f, open(out + ".pred", "rb") as g:
                    self.assertEqual(self.run_c(f.read(), X[:500]), (0, list(g.read())))
        self.assertEqual(log["cp32"]["rules"], 32)
        self.assertGreater(log["cp512"]["rules"], 32)
        self.assertGreater(log["cp512"]["train_accuracy"], log["cp32"]["train_accuracy"])


class DecideMainExit(unittest.TestCase):
    """K732: an unexpected exception in decide.py's __main__ entry exits 3, like meter.py's."""

    def test_main_unexpected_exception_exits_3(self):
        import decide
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "r.json")
            with open(p, "w") as f:
                json.dump({"task": "t"}, f)
            argv, sys.argv = sys.argv, [decide.__file__, p]
            try:
                with mock.patch("json.load", side_effect=RuntimeError("boom")), \
                        self.assertRaises(SystemExit) as cm:
                    runpy.run_path(decide.__file__, run_name="__main__")
            finally:
                sys.argv = argv
            self.assertEqual(cm.exception.code, 3)


class DecideCP(unittest.TestCase):
    """PLAN.md, step 2: cp512 against the better of linear and mlp16, by accuracy first and then by instructions."""

    def result(self, task, right, ir):
        """right: of 1,000 items, how many each family gets right; three seeds alike"""
        import numpy as np
        b64 = lambda a: base64.b64encode(np.asarray(a, dtype=np.uint8).tobytes()).decode()
        arts = {f"{f}-s{s}": dict(family=f, seed=s, pred_b64=b64(np.arange(1000) >= n), ir_per_item=ir[f], ns_rounds=[1.0, 1.0], train={})
                for f, n in right.items() for s in (1, 2, 3)}
        return dict(task=task, eval_y_b64=b64(np.zeros(1000)), artifacts=arts, problems=[])

    def verdict(self, text, adult, problems=()):
        import decide_cp
        ir = dict(linear=1000, mlp16=5000)
        rows = [self.result(t, dict(linear=600, mlp16=500, cp512=n), dict(ir, cp512=i))
                for t, (n, i) in (("optdigits", (300, 100)), ("text", text), ("adult", adult))]
        return decide_cp.verdict({r["task"]: decide_cp.compare(r) for r in rows}, list(problems))

    def test_the_rule(self):
        good, dear, worse = (600, 100), (700, 920), (550, 100)      # 920 x 1.10 is above the baseline's 1,000
        self.assertEqual(self.verdict(good, good), "supported")
        self.assertEqual(self.verdict(good, worse), "mixed")
        self.assertEqual(self.verdict(dear, good), "mixed")
        self.assertEqual(self.verdict(dear, worse), "weakened")
        self.assertEqual(self.verdict(good, good, ["text: C output differs"]), "invalid")

    def test_within_two_errors_is_matched_and_the_better_baseline_counts(self):
        import decide_cp
        ir = dict(linear=1000, mlp16=5000, cp512=100)
        got = lambda n, m16=500: decide_cp.compare(self.result("text", dict(linear=600, mlp16=m16, cp512=n), ir))["cp512"]
        self.assertTrue(got(597)["matched"])                        # 3 items: SE 0.0017, so within 2 SE
        self.assertFalse(got(590)["matched"])                       # 10 items: SE 0.0031
        self.assertEqual((got(597)["against"], got(597, 601)["against"]), ("linear", "mlp16"))

    def test_beating_a_dear_baseline_is_no_lead_where_a_cheap_one_is_as_accurate(self):
        import decide_cp
        ir = dict(linear=100, mlp16=600, cp512=300)
        got = lambda linear: decide_cp.compare(self.result("text", dict(linear=linear, mlp16=600, cp512=599), ir))["cp512"]
        self.assertEqual((got(599)["against"], got(599)["cost_against"], got(599)["leads"]), ("mlp16", "linear", False))   # separate review
        self.assertEqual((got(500)["cost_against"], got(500)["leads"]), ("mlp16", True))   # linear is far behind: its cost does not count

    def test_a_cheap_baseline_counts_when_the_family_is_not_clearly_ahead_of_it(self):
        """Separate review: linear is 10 items behind mlp16 on the same rows, which is clear. The rules err on other rows, so their
        gap to both is noise. Linear is then as good as they are, and cheaper."""
        import decide_cp
        import numpy as np
        b64 = lambda a: base64.b64encode(np.asarray(a, dtype="<u1").tobytes()).decode()
        rows = np.arange(1000)
        for n, leads in (585, False), (595, False), (640, True):    # 5 items behind linear, 5 ahead, and 50 ahead (SE 0.015)
            r = self.result("text", dict(linear=590, mlp16=600, cp512=0), dict(linear=100, mlp16=600, cp512=300))
            for s in (1, 2, 3):
                r["artifacts"][f"cp512-s{s}"]["pred_b64"] = b64((rows < 100) | (rows >= n + 100))
            got = decide_cp.compare(r)["cp512"]
            self.assertAlmostEqual(got["accuracy"], n / 1000)
            self.assertTrue(got["matched"])
            self.assertEqual((got["cost_against"], got["leads"]), ("mlp16", True) if leads else ("linear", False), n)

    def test_each_family_runs_in_its_own_program(self):
        for prog, fams in dict(table="linear mlp16 mlp32 mlp64", lgn="lgn", cp="cp32 cp128 cp512", tree="tree tree128").items():
            self.assertEqual({meter.program(f) for f in fams.split()}, {"infer_" + prog})

    def test_the_tree_is_judged_by_its_own_size(self):
        import decide_cp
        right = {"linear": 600, "mlp16": 500, "cp512": 300, "tree": 600, "tree128": 600}
        ir = {"linear": 1000, "mlp16": 5000, "cp512": 100, "tree": 100, "tree128": 2000}
        own = {"linear.own": 35, "mlp16.own": 130, "tree.own": 25, "tree128.own": 25}
        def tables(family, **changed):
            cost = dict(ir, **dict(own, **{k + ".own": v for k, v in changed.items()}))
            return {t: decide_cp.judge(self.result(t, dict(right, **{f: right[f[:-4]] for f in own}), cost), family) for t in ("optdigits", "text", "adult")}
        for family, decides, want in ("cp", "cp512", "weakened"), ("tree", "tree", "supported"):
            self.assertEqual(decide_cp.SIZES[family][0], decides)
            self.assertEqual(decide_cp.verdict(tables(family), [], decides), want)
        got = tables("tree")["text"]
        self.assertEqual((got["tree128"]["generic"], got["tree128"]["own"]["leads"], got["tree128"]["leads"]), (False, True, False))   # too dear once
        got = tables("tree", tree=33)["text"]["tree"]               # 33 x 1.10 is above linear's 35: no lead like for like
        self.assertEqual((got["generic"], got["own"]["leads"], got["leads"]), (True, False, False))
        self.assertEqual(decide_cp.verdict(tables("tree", tree=33), [], "tree"), "weakened")
        alone = {t: decide_cp.judge(self.result(t, right, ir), "tree") for t in ("optdigits", "text", "adult")}
        self.assertEqual(decide_cp.verdict(alone, [], "tree"), "invalid")                                    # no programs of their own

    def test_a_missing_task_or_family_is_no_verdict(self):
        import decide_cp
        ir = dict(linear=1000, mlp16=5000, cp512=100)
        full = {t: decide_cp.compare(self.result(t, dict(linear=600, mlp16=500, cp512=600), ir)) for t in ("optdigits", "text", "adult")}
        self.assertEqual(decide_cp.verdict(full, []), "supported")
        for t in full:
            self.assertEqual(decide_cp.verdict({k: v for k, v in full.items() if k != t}, []), "invalid", t)
        for f in ("linear", "mlp16", "cp512"):
            part = decide_cp.compare(self.result("text", {k: 600 for k in ("linear", "mlp16", "cp512") if k != f}, ir))
            self.assertEqual(decide_cp.verdict(dict(full, text=part), []), "invalid", f)


if __name__ == "__main__":
    unittest.main()
