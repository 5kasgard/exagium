"""run_one.py's telemetry against known costs (Q101). Runs in CI through the import in test_experiments.py."""
import asyncio, contextlib, dis, hashlib, io, json, os, shutil, signal, subprocess, sys, tempfile, types, unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import run_one  # noqa: E402

CPU = ("self_cpu_user_s", "self_cpu_system_s", "waited_children_cpu_user_s", "waited_children_cpu_system_s")
RULE = "def rule(r):\n    return {'verdict': 'holds', 'why': 'a'}\n"
# burns CPU until the process's own CPU clock says so: a known answer whatever the host's speed or load
BURN = "import time\ndef burn(s):\n    t = time.process_time()\n    while time.process_time() - t < s:\n        pass\n"
CHILD = "import subprocess, sys\nBURN = " + repr(BURN + "burn(0.3)\n") + "\n"


class RunTelemetry(unittest.TestCase):
    def go(self, body, rule=RULE, rc=0):
        """(verdict.json, the bytes that ran) of an experiment with this run() body, through run_one.main."""
        src = "PLAN = 'x' * 50\n" + body + rule
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tmp_telemetry.py")
            with open(path, "w") as f:
                f.write(src)
            with mock.patch.object(run_one, "HERE", d):   # its own folder: nothing is written into the repository
                self.addCleanup(lambda: sys.path.remove(d) if d in sys.path else None)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run_one.main("tmp_telemetry", os.path.join(d, "out")), rc)
            with open(os.path.join(d, "out", "verdict.json")) as f:
                return json.load(f), src

    def cpu(self, t, who):
        return t[f"{who}_cpu_user_s"] + t[f"{who}_cpu_system_s"]

    def test_own_cpu_is_self_not_children(self):
        v, src = self.go(BURN + "def run():\n    burn(0.3)\n    return {}\n")
        t = v["telemetry"]
        self.assertEqual((t["run"], t["scope"], t["unavailable"]), ("returned", "run() only", {}))
        self.assertGreaterEqual(self.cpu(t, "self"), 0.28)
        self.assertLess(self.cpu(t, "waited_children"), 0.1)
        self.assertGreaterEqual(t["wall_s"], 0.28)
        self.assertEqual(v["verdict"], {"verdict": "holds", "why": "a"})
        self.assertEqual(v["content_sha256"], hashlib.sha256(src.encode()).hexdigest())
        self.assertIn("finished", v)

    def test_waited_child_is_children_not_self(self):
        t = self.go(CHILD + "def run():\n    subprocess.run([sys.executable, '-I', '-c', BURN], check=True)\n    return {}\n")[0]["telemetry"]
        self.assertGreaterEqual(self.cpu(t, "waited_children"), 0.28)
        self.assertLess(self.cpu(t, "self"), 0.2)

    def test_child_not_waited_for_is_not_counted(self):
        """The limit the field's name states: this child burnt 0.3 s before run() returned, and none of it is seen."""
        body = CHILD + ("import os\nP = []\ndef run():\n    P.append(subprocess.Popen([sys.executable, '-I', '-c', BURN]))\n"
                        "    os.waitid(os.P_PID, P[0].pid, os.WEXITED | os.WNOWAIT)\n    return {}\n")
        rule = "def rule(r):\n    P[0].wait()\n    return {'verdict': 'holds', 'why': 'a'}\n"
        t = self.go(body, rule)[0]["telemetry"]
        self.assertGreaterEqual(t["wall_s"], 0.28)
        self.assertLess(self.cpu(t, "waited_children"), 0.1)

    def test_sleep_is_wall_not_cpu_and_load_and_rule_are_outside(self):
        v, _ = self.go(BURN + "burn(0.3)\ndef run():\n    time.sleep(0.3)\n    return {}\n",
                       "def rule(r):\n    burn(0.3)\n    return {'verdict': 'fails', 'why': 'a'}\n")
        t = v["telemetry"]
        self.assertGreaterEqual(t["wall_s"], 0.29)
        self.assertLess(self.cpu(t, "self"), 0.2)
        self.assertEqual(v["verdict"]["verdict"], "fails")

    def test_failed_runs_are_measured_and_stay_invalid(self):
        for end, said in (("raise ValueError('no')", "ValueError: no"), ("raise SystemExit(3)", "SystemExit: 3")):
            v, _ = self.go(BURN + f"def run():\n    burn(0.2)\n    {end}\n", rc=1)
            self.assertEqual((v["verdict"]["verdict"], v["telemetry"]["run"]), ("invalid", "raised"))
            self.assertTrue(v["verdict"]["why"].startswith("run() failed: "))
            self.assertIn(said, v["verdict"]["why"])
            self.assertGreaterEqual(self.cpu(v["telemetry"], "self"), 0.18)
            self.assertNotIn("finished", v)   # as before: a failed run() has no finish time

    def test_returned_is_about_run_not_about_the_verdict(self):
        for body, rule in (("def run():\n    return {1, 2}\n", RULE),                       # a result JSON cannot hold
                           ("def run():\n    return {}\n", "def rule(r):\n    return 'holds'\n")):   # a rule without a verdict
            v, _ = self.go(body, rule, rc=1)
            self.assertEqual((v["verdict"]["verdict"], v["telemetry"]["run"]), ("invalid", "returned"))

    def test_unavailable_is_null_with_a_reason_and_the_verdict_stands(self):
        def broken(*_):
            raise OSError("no reading")
        body = "def run():\n    return {}\n"
        half = types.SimpleNamespace(RUSAGE_SELF=0, getrusage=run_one.resource.getrusage)   # a platform without RUSAGE_CHILDREN
        for fake, gone, why in ((None, CPU, "no resource module"),
                                (types.SimpleNamespace(RUSAGE_SELF=0, RUSAGE_CHILDREN=-1, getrusage=broken), CPU, "reading failed: OSError"),
                                (half, CPU[2:], "AttributeError")):
            with mock.patch.object(run_one, "resource", fake):
                v, _ = self.go(body)
            t = v["telemetry"]
            self.assertEqual(v["verdict"]["verdict"], "holds")
            self.assertEqual({k for k in ("wall_s",) + CPU if t[k] is None}, set(gone))
            self.assertEqual(set(t["unavailable"]), set(gone))
            for k in gone:
                self.assertIn(why, t["unavailable"][k])
        clock = types.SimpleNamespace(monotonic=broken, strftime=run_one.time.strftime, gmtime=run_one.time.gmtime)
        with mock.patch.object(run_one, "time", clock):
            v, _ = self.go(body)
        self.assertIsNone(v["telemetry"]["wall_s"])
        self.assertEqual((list(v["telemetry"]["unavailable"]), v["verdict"]["verdict"]), (["wall_s"], "holds"))

    def test_a_clock_going_back_is_not_a_measurement(self):
        ticks = iter((5.0, 4.0))
        clock = types.SimpleNamespace(monotonic=lambda: next(ticks), strftime=run_one.time.strftime, gmtime=run_one.time.gmtime)
        with mock.patch.object(run_one, "time", clock):
            t = self.go("def run():\n    return {}\n")[0]["telemetry"]
        self.assertIsNone(t["wall_s"])
        self.assertIn("not usable", t["unavailable"]["wall_s"])

    def test_a_clock_that_exits_or_cannot_be_printed_keeps_the_verdict(self):
        class Rude(type):
            __name__ = property(lambda cls: 1 / 0)
        for bad in (SystemExit(0), type("E", (Exception,), {"__str__": lambda s: 1 / 0})(), Rude("E", (Exception,), {})()):
            clock = types.SimpleNamespace(monotonic=mock.Mock(side_effect=bad), strftime=run_one.time.strftime, gmtime=run_one.time.gmtime)
            with mock.patch.object(run_one, "time", clock):
                v, _ = self.go("def run():\n    return {}\n")
            self.assertEqual((v["verdict"]["verdict"], v["telemetry"]["wall_s"]), ("holds", None))
            self.assertEqual(v["telemetry"]["unavailable"], {"wall_s": "reading failed: " + ("SystemExit" if type(bad) is SystemExit else "E")})

    def test_ignored_sigchld_is_unavailable_not_zero(self):
        """The kernel then reaps children itself and leaves their CPU out of RUSAGE_CHILDREN."""
        self.addCleanup(signal.signal, signal.SIGCHLD, signal.getsignal(signal.SIGCHLD))
        t = self.go(CHILD + "import signal\ndef run():\n    signal.signal(signal.SIGCHLD, signal.SIG_IGN)\n"
                    "    subprocess.run([sys.executable, '-I', '-c', BURN])\n    return {}\n")[0]["telemetry"]
        self.assertEqual([t[k] for k in CPU[2:]], [None, None])
        self.assertIn("SIGCHLD", t["unavailable"][CPU[2]])
        self.assertIsNotNone(t["self_cpu_user_s"])

    def test_a_reading_without_the_field_says_so(self):
        fake = types.SimpleNamespace(RUSAGE_SELF=0, RUSAGE_CHILDREN=-1, getrusage=lambda who: None)
        with mock.patch.object(run_one, "resource", fake):
            t = self.go("def run():\n    return {}\n")[0]["telemetry"]
        self.assertEqual({t["unavailable"][k] for k in CPU}, {"no such field in the reading"})

    def test_a_failing_probe_never_changes_the_outcome(self):
        """The probe itself fails, from its first call (before run()) or its second (after it, or while it raises)."""
        real, usage = run_one._signal, run_one.resource
        for exc in (OSError("probe"), SystemExit(0), asyncio.CancelledError()):   # the last is not an Exception
            said = "reading failed: " + type(exc).__name__
            def flaky(ok, good):
                """good() for the first ok calls, then exc."""
                calls = iter([good] * ok)
                def probe(*a):
                    for g in calls:
                        return g(*a)
                    raise exc
                return probe
            for ok in (0, 1):
                fields = property(flaky(2 * ok, lambda u: 0.0))   # read twice (self, children) at each end
                broken = (("_signal", types.SimpleNamespace(getsignal=flaky(ok, real.getsignal)),
                           CPU[2:], "cannot tell whether SIGCHLD is ignored: " + said),
                          ("resource", types.SimpleNamespace(RUSAGE_SELF=0, RUSAGE_CHILDREN=-1, getrusage=flaky(2 * ok, usage.getrusage)), CPU, said),
                          ("resource", types.SimpleNamespace(RUSAGE_SELF=0, RUSAGE_CHILDREN=-1, getrusage=lambda who, f=fields: type(
                              "U", (), {"ru_utime": f, "ru_stime": 0.0})()), (CPU[0], CPU[2]), said),
                          ("round", flaky(0, None), ("wall_s",) + CPU, said))
                for name, fake, gone, why in broken:
                    for end, rc, last in (("return {}", 0, None), ("raise ValueError('original')", 1, "ValueError: original"),
                                          ("raise SystemExit(3)", 1, "SystemExit: 3")):
                        with self.subTest(exc=said, probe=name, calls_that_work=ok, end=end), mock.patch.object(run_one, name, fake):
                            v, _ = self.go(f"def run():\n    {end}\n", rc=rc)
                            self.own_error_only(v, last)
                            t = v["telemetry"]
                            self.assertEqual(t["unavailable"], dict.fromkeys(gone, why))
                            self.assertEqual({k for k in ("wall_s",) + CPU if t[k] is None}, set(gone))

    def own_error_only(self, v, last):
        self.assertEqual(v["verdict"]["verdict"], "invalid" if last else "holds")
        self.assertEqual(v["telemetry"]["run"], "raised" if last else "returned")
        if last:   # the experiment's own error, and nothing of the probe's
            self.assertTrue(v["verdict"]["why"].rstrip().endswith(last), v["verdict"]["why"])
            self.assertNotIn("During handling", v["verdict"]["why"])
            self.assertNotIn("in probe", v["verdict"]["why"])

    def test_what_an_experiment_replaces_neither_reaches_telemetry_nor_is_used_up_by_it(self):
        """The first review of PR #726 (signal.getsignal raising turned a holds into an invalid without result.json), the second
        (simulated clocks lost ticks; a Decimal round left half a verdict.json) and the third (a SIGCHLD handler's own == ran). Each in its own process, as experiment.yml runs
        it. The outcomes are those of the runner before telemetry (84485fa) on the same bodies."""
        bad = "import asyncio, builtins, decimal, itertools, resource, signal, time\ndef bad(*a):\n    raise OSError('probe')\n"
        replaced = {"signal.getsignal = bad": ("{}", {}), "resource.getrusage = bad": ("{}", {}), "builtins.round = bad": ("{}", {}),
                    "builtins.round = lambda x, n=0: decimal.Decimal(1)": ("{}", {}),
                    "T = iter([0., 1.]); time.monotonic = lambda: next(T)": ("{'d': -time.monotonic() + time.monotonic()}", {"d": 1.0}),
                    "C = itertools.count(); time.monotonic = lambda: float(next(C))": ("{'t': time.monotonic()}", {"t": 0.0}),
                    "time.monotonic = lambda: 100.0": ("{}", {}),
                    # the third review: a CPU clock simulated by a property on struct_rusage lost its ticks to telemetry
                    "T = iter([1., 2.]); resource.struct_rusage.ru_utime = property(lambda s: next(T))": (
                        "{'d': -resource.getrusage(0).ru_utime + resource.getrusage(0).ru_utime}", {"d": 1.0}),
                    # the third review: an experiment's own SIGCHLD handler was asked == SIG_IGN by telemetry, running its code from there
                    "C = []; signal.signal(signal.SIGCHLD, type('H', (), {'__eq__': lambda s, o: C.append(o) or False, '__hash__': object.__hash__, "
                    "'__call__': lambda s, *a: None})())": ("{'compared': len(C)}", {"compared": 0}),
                    # GPT's second review of PR #726: a CPU clock simulated through getattr lost both its ticks, and the verdict with them
                    "real, C = builtins.getattr, iter([1., 2.]); builtins.getattr = lambda o, n, *a: next(C) if n == 'ru_utime' else real(o, n, *a)": (
                        "{'d': -getattr(resource.getrusage(0), 'ru_utime') + getattr(resource.getrusage(0), 'ru_utime')}", {"d": 1.0})}
        for code, (value, result) in replaced.items():
            for before in (True, False):
                for end, rc, last in ((f"return {value}", 0, None), ("raise ValueError('original')", 1, "ValueError: original"),
                                      ("raise KeyboardInterrupt", -signal.SIGINT, None)):
                    body = f"{code}\ndef run():\n    time.sleep(0.02)\n    {end}\n" if before else (
                        f"def run():\n    global T, C; {code}\n    time.sleep(0.02)\n    {end}\n")
                    with self.subTest(code=code, before_run=before, end=end):
                        got, files, err = self.process(bad + body)
                        self.assertEqual(got, rc, err)
                        if rc < 0:   # interrupted: the process dies of it and writes nothing
                            self.assertEqual(files, {})
                            continue
                        self.assertEqual(files.get("result.json"), None if last else result)
                        self.own_error_only(files["verdict.json"], last)
                        t = files["verdict.json"]["telemetry"]
                        self.assertEqual(t["unavailable"], {})
                        self.assertGreaterEqual(t["wall_s"], 0.019)   # the real clock, not the experiment's

    def test_a_replaced_builtin_that_signal_getsignal_would_use_keeps_its_answers(self):
        """The third review of PR #726: signal.getsignal is Python and looks up isinstance (and int, and the enum machinery) each
        time it runs, so telemetry's SIGCHLD reading used up an answer the experiment had kept for rule(). The runner before
        telemetry (fd24a20) gives exit 0 and holds with why (True, False) on this experiment."""
        body = ("import builtins\nreal, A = builtins.isinstance, iter([True, False])\n"
                "def fake(o, c):\n    return next(A) if c is int and type(o) is int and o == 0 else real(o, c)\n"
                "def run():\n    builtins.isinstance = fake\n    return {}\n")
        rule = ("def rule(r):\n    try:\n        got = (isinstance(0, int), isinstance(0, int))\n    finally:\n        builtins.isinstance = real\n"
                "    return {'verdict': 'holds' if got == (True, False) else 'fails', 'why': repr(got)}\n")
        rc, files, err = self.process(body, rule)
        self.assertEqual(rc, 0, err)
        self.assertEqual(files["verdict.json"]["verdict"], {"verdict": "holds", "why": "(True, False)"})
        self.assertEqual(files["result.json"], {})
        self.assertEqual(files["verdict.json"]["telemetry"]["unavailable"], {})

    def test_after_the_load_telemetry_names_nothing_an_experiment_can_replace(self):
        """The same review, for every name and not only getattr: what the methods that run after the load look up must be the
        runner's own, so neither a builtin nor a module."""
        def names(code):
            yield from (i.argval for i in dis.get_instructions(code) if i.opname == "LOAD_GLOBAL")
            for c in code.co_consts:
                if isinstance(c, types.CodeType):
                    yield from names(c)
        later = [getattr(f, "__func__", f).__code__ for n, f in vars(run_one.Telemetry).items()
                 if n not in ("__init__", "_bind") and hasattr(getattr(f, "__func__", f), "__code__")]
        used, own = {n for code in later for n in names(code)}, vars(run_one)
        self.assertEqual({n for n in used if n not in own or isinstance(own[n], types.ModuleType)}, set())
        self.assertLessEqual({"getattr", "round", "BaseException"}, used)   # the check sees the names it is about

    def process(self, body, rule=RULE):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(run_one.__file__, d)
            with open(os.path.join(d, "tmp_probe.py"), "w") as f:
                f.write("PLAN = 'x' * 50\n" + body + rule)
            r = subprocess.run([sys.executable, "-I", os.path.join(d, "run_one.py"), "tmp_probe", os.path.join(d, "out")],
                               capture_output=True, text=True)
            files = {}
            for name in os.listdir(os.path.join(d, "out")):
                with open(os.path.join(d, "out", name)) as f:
                    files[name] = json.load(f)
        return r.returncode, files, r.stderr[-500:]

    def test_telemetry_that_cannot_start_is_all_null(self):
        """Even when the reading at the end works: there is nothing to subtract from."""
        with mock.patch.object(run_one.Telemetry, "_cpu", side_effect=(RuntimeError("no"), dict.fromkeys(CPU, 1.0))):
            v, _ = self.go("def run():\n    return {}\n")
        self.assertEqual(v["verdict"]["verdict"], "holds")
        self.assertEqual(v["telemetry"]["unavailable"], dict.fromkeys(("wall_s",) + CPU, "reading failed: RuntimeError"))
        self.assertEqual({v["telemetry"][k] for k in ("wall_s",) + CPU}, {None})

    def test_an_interrupt_during_a_reading_still_stops_the_process(self):
        with mock.patch.object(run_one.Telemetry, "_cpu", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.go("def run():\n    return {}\n")

    def test_killed_run_leaves_no_telemetry(self):
        """The command as experiment.yml gives it, stopped from outside: no verdict.json, so nothing calls it measured."""
        with tempfile.TemporaryDirectory() as d:
            with open(run_one.__file__) as h:
                runner = h.read()
            for f, s in (("run_one.py", runner),
                         ("tmp_kill.py", "import os, signal\nPLAN = 'x' * 50\ndef run():\n    os.kill(os.getpid(), signal.SIGKILL)\n" + RULE)):
                with open(os.path.join(d, f), "w") as h:
                    h.write(s)
            r = subprocess.run([sys.executable, "-I", os.path.join(d, "run_one.py"), "tmp_kill", os.path.join(d, "out")], capture_output=True)
            self.assertEqual(r.returncode, -9, r.stderr[-500:])
            self.assertEqual(os.listdir(os.path.join(d, "out")), [])


if __name__ == "__main__":
    unittest.main()
