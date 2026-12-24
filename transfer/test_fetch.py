"""fetch(): an expired TLS certificate falls back to an unverified fetch, and only the sha256 pin decides. Offline."""
import hashlib, io, os, ssl, sys, tempfile, unittest, urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import tasks  # noqa: E402
import meter  # noqa: E402
from test_cp_fixture import CPPredict, CPBytes, TrainCP  # noqa: E402,F401  Q54 steps a and b: run with this file in CI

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
    def test_wall_ns_has_timeout(self):
        calls = []

        def fake_run(*args, **kwargs):
            calls.append(kwargs)
            return mock.Mock(returncode=0)

        with mock.patch.object(meter.subprocess, "run", fake_run):
            meter.wall_ns("prog", "w", "x", 0, 0)
        self.assertIn("timeout", calls[0])
        self.assertEqual(calls[0]["timeout"], meter.TIMEOUT_S)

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


if __name__ == "__main__":
    unittest.main()
