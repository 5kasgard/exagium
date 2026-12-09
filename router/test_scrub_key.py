"""Tests for scrub_key.py (Q83): every common form of the key is gone, other text is untouched, the key is never printed."""
import base64, gzip, io, json, os, sys, tempfile, unittest, urllib.parse
from contextlib import redirect_stdout
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scrub_key as S

KEY = "sk-or-v1-abc/def+ghi=jkl&0123456789"


class T(unittest.TestCase):
    def run_on(self, files, key=KEY):
        with tempfile.TemporaryDirectory() as d:
            for name, data in files.items():
                p = os.path.join(d, name)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with (gzip.open if name.endswith(".gz") else open)(p, "wb") as fh:
                    fh.write(data)
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"SCRUB_KEY": key}), redirect_stdout(out):
                self.assertEqual(S.main([d]), 0)
            got = {n: (gzip.open if n.endswith(".gz") else open)(os.path.join(d, n), "rb").read() for n in files}
        self.assertNotIn(KEY, out.getvalue())
        return got, out.getvalue()

    def test_every_form_is_replaced_in_plain_and_gz_files(self):
        text = "\n".join([KEY, urllib.parse.quote(KEY, safe=""), urllib.parse.quote_plus(KEY), json.dumps({"k": KEY}),
                          base64.b64encode(KEY.encode()).decode(), "harmless line"]).encode()
        got, msg = self.run_on({"events.jsonl": text, "sub/events.jsonl.gz": text, "stderr.txt": b"no secret here"})
        for name in ("events.jsonl", "sub/events.jsonl.gz"):
            for f in S.forms(KEY):
                self.assertNotIn(f, got[name], (name, f))
            self.assertIn(b"harmless line", got[name])
        self.assertEqual(got["stderr.txt"], b"no secret here")
        self.assertIn("in 2 file(s)", msg)

    def test_no_key_is_a_no_op(self):
        got, msg = self.run_on({"a.txt": KEY.encode()}, key="")
        self.assertEqual(got["a.txt"], KEY.encode())
        self.assertIn("nothing to scrub", msg)


if __name__ == "__main__":
    unittest.main()
