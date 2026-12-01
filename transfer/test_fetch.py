"""fetch(): an expired TLS certificate falls back to an unverified fetch, and only the sha256 pin decides. Offline."""
import hashlib, io, os, ssl, sys, tempfile, unittest, urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import tasks  # noqa: E402
import meter  # noqa: E402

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

    def test_expired_cert_wrong_bytes_not_cached(self):
        """Z1-F039: on TLS fallback, bad bytes must not be cached; a re-run retries the download."""
        src = {"x.data": ("https://example.invalid/x.data", hashlib.sha256(GOOD).hexdigest())}
        call_count = [0]

        def urlopen(url, timeout=None, context=None):
            call_count[0] += 1
            if context is None:
                raise urllib.error.URLError(ssl.SSLCertVerificationError("certificate has expired"))
            return Resp(b"tampered\n")

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(tasks.SOURCES, src, clear=True), \
                mock.patch.object(tasks.urllib.request, "urlopen", urlopen):
            # First attempt: should fail hash check
            with self.assertRaises(SystemExit):
                tasks.fetch("x.data", d)
            # Second attempt: should NOT use cached bad bytes, should retry download (2 more calls)
            with self.assertRaises(SystemExit):
                tasks.fetch("x.data", d)
            # Each attempt makes 2 calls (verified + unverified), so 4 total
            self.assertEqual(call_count[0], 4)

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


if __name__ == "__main__":
    unittest.main()
