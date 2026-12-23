"""run_one.py's telemetry against known costs (Q101). Runs in CI through the import in test_experiments.py."""
import contextlib, hashlib, io, json, os, signal, subprocess, sys, tempfile, types, unittest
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

    def test_an_experiment_that_breaks_the_clock_keeps_its_verdict(self):
        with mock.patch.object(run_one, "time", types.SimpleNamespace(**vars(run_one.time))):
            v, _ = self.go("import sys\ndef run():\n    sys.modules['run_one'].time.monotonic = lambda: 'x'\n    return {}\n")
        self.assertEqual((v["verdict"]["verdict"], v["telemetry"]["wall_s"]), ("holds", None))
        self.assertIn("TypeError", v["telemetry"]["unavailable"]["wall_s"])

    def test_a_clock_that_exits_or_cannot_be_printed_keeps_the_verdict(self):
        for bad in ("raise SystemExit(0)", "raise type('E', (Exception,), {'__str__': lambda s: 1 / 0})()"):
            with mock.patch.object(run_one, "time", types.SimpleNamespace(**vars(run_one.time))):
                v, _ = self.go(f"import sys\ndef bad():\n    {bad}\ndef run():\n    sys.modules['run_one'].time.monotonic = bad\n    return {{}}\n")
            self.assertEqual((v["verdict"]["verdict"], v["telemetry"]["wall_s"]), ("holds", None))
            self.assertIn("reading failed", v["telemetry"]["unavailable"]["wall_s"])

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
