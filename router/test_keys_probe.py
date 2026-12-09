"""Offline tests for keys_probe.py: no network; the key never appears in any output, on any path (queue Q84)."""
import io, json, os, re, sys, unittest, urllib.error, urllib.parse
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import keys_probe as K

KEY = "s3cret/K+E=Y&123"
FORMS = (KEY, urllib.parse.quote(KEY, safe=""))


class Resp:
    def __init__(self, status=200, headers=None):
        self.status, self.headers = status, headers or {}
    def __enter__(self): return self
    def __exit__(self, *a): return False


class T(unittest.TestCase):
    def run_main(self, name, env, opener=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), redirect_stdout(out), redirect_stderr(err):
            if opener:
                with mock.patch.object(K.OPENER, "open", side_effect=opener):
                    self.assertEqual(K.main(name), 0)
            else:
                self.assertEqual(K.main(name), 0)
        text = out.getvalue() + err.getvalue()
        for f in FORMS:
            self.assertNotIn(f, text, name)
        return json.loads(out.getvalue())

    def test_missing_and_unprobed(self):
        self.assertEqual(self.run_main("SCALEWAY_SECRET_KEY", {})["skipped"], "secret not set")
        self.assertEqual(self.run_main("UPSTASH_API_KEY", {"UPSTASH_API_KEY": KEY})["skipped"], "UPSTASH_EMAIL not set")
        legacy = "0123456789abcdef0123456789abcdef"   # a legacy-shaped key needs the username; a token does not
        self.assertEqual(self.run_main("KAGGLE_API_KEY", {"KAGGLE_API_KEY": legacy})["skipped"], "KAGGLE_USERNAME not set")

    def test_every_path_hides_the_key(self):
        seen = []
        def ok(req, timeout):
            seen.append(req.full_url)
            return Resp(200, {"X-RateLimit-Remaining": "9", "X-RateLimit-Echo": KEY, "RateLimit-Policy": "a|b\nc", "Set-Cookie": "x"})
        def http_error(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 401, "denied " + req.full_url, {"Retry-After": "5"}, None)
        def redirect(req, timeout):   # what the no-redirect opener raises on a 3xx
            raise urllib.error.HTTPError(req.full_url, 302, "Found", {"Location": "http://evil.example/?k=" + KEY}, None)
        def crash(req, timeout):
            raise ValueError("boom " + req.full_url)
        for name in K.PROBES:
            env = {name: KEY, "UPSTASH_EMAIL": "a@b.c", "KAGGLE_USERNAME": "u"}
            r = self.run_main(name, env, ok)
            self.assertEqual(r["status"], 200)
            self.assertEqual(r["limits"]["x-ratelimit-remaining"], "9")
            self.assertEqual(r["limits"]["x-ratelimit-echo"], "[dropped: contains the key]")
            self.assertNotRegex(r["limits"]["ratelimit-policy"], r"[|\n]")
            self.assertEqual(self.run_main(name, env, http_error)["status"], 401)
            self.assertEqual(self.run_main(name, env, redirect)["status"], 302)
            self.assertEqual(self.run_main(name, env, crash)["error"], "ValueError")
        self.assertTrue(any(urllib.parse.quote(KEY, safe="") in u for u in seen))   # query probes really send the key

    def test_redirects_are_refused(self):
        self.assertIsNone(K.NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://x"))

    def test_wrong_key_control(self):
        def has_wrong(req):
            if K.WRONG_KEY in req.full_url:
                return True
            auth = req.get_header("Authorization") or ""
            if auth.startswith("Basic "):
                import base64
                return K.WRONG_KEY in base64.b64decode(auth.split(" ", 1)[1]).decode()
            return K.WRONG_KEY in auth
        env = {"SCALEWAY_SECRET_KEY": KEY, "OPENALEX_API_KEY": KEY, "UPSTASH_API_KEY": KEY, "UPSTASH_EMAIL": "a@b.c"}
        for name in ("SCALEWAY_SECRET_KEY", "OPENALEX_API_KEY", "UPSTASH_API_KEY"):
            r = self.run_main(name, env, lambda req, timeout: Resp(401 if has_wrong(req) else 200))
            self.assertEqual((r["status"], r["control_status"]), (200, 401), name)
            self.assertTrue(r["key_proven"], name)
            self.assertNotEqual(K.WRONG_KEY, KEY)
            self.assertNotIn(K.WRONG_KEY, json.dumps(r), name)
        r = self.run_main("SCALEWAY_SECRET_KEY", env, lambda req, timeout: Resp(200))
        self.assertEqual((r["control_status"], r["key_proven"]), (200, False))
        self.assertFalse(r["ok"])   # K190: a server that answers 200 to anyone proves nothing
        self.assertIn("does not check the key", r["unproven"])
        r = self.run_main("SCALEWAY_SECRET_KEY", env, lambda req, timeout: Resp(429 if has_wrong(req) else 200))
        self.assertEqual((r["ok"], r["control_status"]), (False, 429))
        self.assertIn("not proven", r["unproven"])   # a rate-limited control says nothing about the endpoint

    def test_kaggle_sends_a_token_as_bearer_and_a_legacy_key_as_basic(self):   # K190; kagglesdk BearerAuth
        seen = []
        def answer(req, timeout):
            seen.append(req.get_header("Authorization") or "")
            return Resp(200)
        r = self.run_main("KAGGLE_API_KEY", {"KAGGLE_API_KEY": "KGAT_" + "x" * 32}, answer)
        self.assertEqual((r["auth"], seen[0].split()[0], r["ok"]), ("bearer", "Bearer", False))   # served logged out
        seen.clear()
        r = self.run_main("KAGGLE_API_KEY", {"KAGGLE_API_KEY": "0123456789abcdef0123456789abcdef", "KAGGLE_USERNAME": "u"}, answer)
        self.assertEqual((r["auth"], seen[0].split()[0]), ("basic-kaggle", "Basic"))

    def test_workflow_steps_match_the_probes(self):
        wf = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "workflows", "keys-probe.yml")).read()
        steps = set(re.findall(r"python3 -I router/keys_probe.py (\w+)", wf))
        self.assertEqual(steps, set(K.PROBES) | set(K.NOT_PROBED))
        for k in steps:   # each secret appears once, in its own step's env
            self.assertEqual(wf.count("secrets." + k), 1, k)
        self.assertEqual(wf.count("secrets.UPSTASH_EMAIL"), 1)
        self.assertEqual(wf.count("secrets.KAGGLE_USERNAME"), 1)


if __name__ == "__main__":
    unittest.main()
