import json, os, sys, unittest, unittest.mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import setup as S


class Setup(unittest.TestCase):
    def setUp(self):
        S.TEAM = None
        self._rt = unittest.mock.patch.object(S, "resolve_team", lambda t: None)
        self._rt.start()

    def tearDown(self):
        self._rt.stop()

    def test_team_id_is_added_to_vercel_calls(self):
        S.TEAM = "team_x"
        seen = []
        class R:
            status = 200
            def read(self): return b"{}"
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with unittest.mock.patch.object(S.urllib.request, "urlopen", lambda req, timeout=0: seen.append(req.full_url) or R()):
            S.call(S.VERCEL, "/v9/projects/x", "t")
            S.call(S.VERCEL, "/v10/projects/p/env?upsert=true", "t")
            S.call(S.NEON, "/projects", "t")
        self.assertEqual(seen, ["https://api.vercel.com/v9/projects/x?teamId=team_x",
                                "https://api.vercel.com/v10/projects/p/env?upsert=true&teamId=team_x",
                                "https://console.neon.tech/api/v2/projects"])
    def test_jwks_is_a_private_rs256_key_set(self):
        k = json.loads(S.jwks())["keys"][0]
        self.assertEqual((k["kty"], k["alg"], k["use"]), ("RSA", "RS256", "sig"))
        for f in ("n", "e", "d", "p", "q", "kid"):
            self.assertTrue(k.get(f), f)

    def test_generated_secrets_are_kept_once_set(self):
        os.environ["VERCEL_API_KEY"] = "t"
        calls = []
        def fake(base, path, token, method="GET", body=None):
            calls.append((method, path, body and body.get("key")))
            if path.startswith("/v9/projects/"):
                return 200, {"id": "p1"}
            if path.endswith("/env") and method == "GET":
                return 200, {"envs": [{"key": "AUTH_SECRET", "target": ["production"]}]}
            return 200, {}
        with unittest.mock.patch.object(S, "call", fake):
            S.main(["gen", "AUTH_SECRET", "secret32"])
            self.assertFalse(any(m == "POST" for m, _, _ in calls))   # exists: not regenerated
            S.main(["gen", "KEY_VAULTS_SECRET", "secret32"])
            self.assertIn(("POST", "/v10/projects/p1/env?upsert=true", "KEY_VAULTS_SECRET"), calls)

    def test_missing_source_is_skipped_not_blanked(self):
        os.environ["VERCEL_API_KEY"] = "t"; os.environ.pop("NOPE", None)
        calls = []
        def fake(base, path, token, method="GET", body=None):
            calls.append(method)
            return (200, {"id": "p1"}) if path.startswith("/v9/") else (200, {"envs": []})
        with unittest.mock.patch.object(S, "call", fake):
            S.main(["env", "GROQ_API_KEY", "NOPE"])
        self.assertNotIn("POST", calls)


    def test_neon_names_the_organization(self):
        seen = []
        def fake(base, path, token, method="GET", body=None):
            seen.append((method, path, body))
            if path == "/users/me/organizations":
                return 200, {"organizations": [{"id": "org-1"}]}
            if path.startswith("/projects?") and method == "GET":
                return 200, {"projects": []}
            if path == "/projects" and method == "POST":
                return 201, {"connection_uris": [{"connection_uri": "postgres://u:p@h/db"}]}
            return 404, {}
        with unittest.mock.patch.object(S, "call", fake):
            uri, made = S.neon_url("t")
        self.assertEqual((uri, made), ("postgres://u:p@h/db", True))
        self.assertIn(("GET", "/projects?org_id=org-1", None), seen)
        self.assertEqual(seen[-1][2]["project"]["org_id"], "org-1")


    def test_build_value_replaces_a_sensitive_entry(self):
        seen = []
        def fake(base, path, token, method="GET", body=None):
            seen.append((method, path, body))
            if method == "GET":
                return 200, {"envs": [{"id": "e1", "key": "S3_ENDPOINT", "type": "sensitive", "target": ["production"]}]}
            return 200, {}
        with unittest.mock.patch.object(S, "call", fake):
            S.put_env("t", "p", "S3_ENDPOINT", "https://x.example", kind="encrypted")
        self.assertIn(("DELETE", "/v9/projects/p/env/e1", None), seen)
        self.assertEqual(seen[-1][2]["type"], "encrypted")


    def test_pg_search_patch(self):
        import tempfile, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parent))
        import patch_lobehub as P
        orig = ("DO $$\nBEGIN\n  IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'pg_search') THEN\n"
                + P.OLD + "  ELSE\n    RAISE NOTICE 'x';\n  END IF;\nEND $$;\n")
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "packages/database/migrations/0090_enable_pg_search.sql"
            f.parent.mkdir(parents=True); f.write_text(orig)
            self.assertIn("now skipped", P.patch(d))
            self.assertIn("EXCEPTION WHEN OTHERS", f.read_text())
            self.assertIn("already", P.patch(d))
            f.write_text("changed")
            with self.assertRaises(SystemExit):
                P.patch(d)


    def test_dns_upsert_creates_dns_only_cname_and_refuses_other_types(self):
        import pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parent))
        import cf_dns as D
        seen = []
        def fake(path, token, method="GET", body=None):
            seen.append((method, path, body))
            if path.startswith("/zones?"):
                return 200, {"result": [{"id": "z"}]}
            if method == "GET":
                return 200, {"result": []}
            return 200, {"result": {}}
        with unittest.mock.patch.object(D, "call", fake), unittest.mock.patch.object(D, "resolves_to_vercel", lambda h: False):
            self.assertIn("created", D.upsert("workbench.exagium.xyz", "t"))
        self.assertEqual(seen[-1][2]["proxied"], False)
        self.assertEqual(seen[-1][2]["content"], "cname.vercel-dns.com")
        def fake_a(path, token, method="GET", body=None):
            if path.startswith("/zones?"):
                return 200, {"result": [{"id": "z"}]}
            return 200, {"result": [{"type": "A", "id": "r"}]}
        with unittest.mock.patch.object(D, "call", fake_a), unittest.mock.patch.object(D, "resolves_to_vercel", lambda h: False), \
                self.assertRaises(SystemExit):
            D.upsert("workbench.exagium.xyz", "t")
        with unittest.mock.patch.object(D, "call", lambda *a, **k: self.fail("no API call when DNS is already right")), \
                unittest.mock.patch.object(D.socket, "gethostbyname_ex", lambda h: ("cname.vercel-dns.com", [h], ["1.2.3.4"])):
            self.assertIn("no change", D.upsert("workbench.exagium.xyz", "t"))


    def test_log_rows_keep_errors_and_redact(self):
        self.assertIsNone(S.log_row({"level": "info", "responseStatusCode": 200, "message": "ok"}))
        line = S.log_row({"level": "error", "requestMethod": "POST", "requestPath": "/trpc/x?input=secret",
                          "responseStatusCode": 500, "timestampInMs": 0,
                          "message": "boom for someone@example.com at forge-abc-team.vercel.app ip 10.1.2.3 "
                                     "tok " + "a" * 40 + " see https://x.y/z"})
        for leak in ("someone@example.com", "vercel.app", "10.1.2.3", "a" * 40, "https://", "secret"):
            self.assertNotIn(leak, line)
        self.assertIn("POST /trpc/x 500 boom", line)


    def test_mobile_build_patch(self):
        import tempfile, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parent))
        import patch_lobehub as P
        pkg = '{"scripts": {' + P.BUILD_OLD + ' && bun run build:next:raw", "build:spa:mobile": "vite build"}}'
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "package.json"
            f.write_text(pkg)
            self.assertIn("now compiles", P.patch_mobile(d))
            self.assertIn("build:spa:raw && bun run build:spa:mobile && bun run build:spa:auth", f.read_text())
            self.assertIn("already", P.patch_mobile(d))
            f.write_text('{"scripts": {"build:raw": "other"}}')
            with self.assertRaises(SystemExit):
                P.patch_mobile(d)


    def test_search_settings_only_list_keys_that_exist(self):
        self.assertEqual(S.search_settings({}), ("", "jina,naive"))
        self.assertEqual(S.search_settings({"HAS_EXA": "true", "HAS_TAVILY": "true", "HAS_BRAVE": "false"}),
                         ("tavily,exa", "exa,jina,naive"))

    def test_usage_report_names_only_this_project(self):
        rows = [
            {"x_ServiceCategory": "Vercel Functions", "ServiceName": "Fluid Active CPU", "ConsumedUnit": "Hours",
             "ConsumedQuantity": 0.5, "ChargePeriodStart": "2026-12-20T08:00:00.000Z", "Tags": {"ProjectName": S.PROJECT}},
            {"x_ServiceCategory": "Vercel Functions", "ServiceName": "Fluid Active CPU", "ConsumedUnit": "Hours",
             "ConsumedQuantity": 0.25, "ChargePeriodStart": "2026-12-21T08:00:00.000Z", "Tags": {"ProjectName": S.PROJECT}},
            {"x_ServiceCategory": "Vercel Functions", "ServiceName": "Fluid Active CPU", "ConsumedUnit": "Hours",
             "ConsumedQuantity": 1.0, "ChargePeriodStart": "2026-12-21T08:00:00.000Z", "Tags": {"ProjectName": "private-site"}},
            {"x_ServiceCategory": "Vercel Delivery Network", "ServiceName": "Edge Requests", "ConsumedUnit": "Requests",
             "ConsumedQuantity": 9, "Tags": {"ProjectName": S.PROJECT}},
        ]
        text = "\n".join(S.usage_report(rows))
        self.assertNotIn("private-site", text)
        self.assertIn("other project 1", text)
        self.assertIn("0.750 Hours", text)          # this project's total
        self.assertIn("2026-12-21        0.250", text)
        self.assertNotIn("Edge Requests", text)       # only Functions usage counts against the CPU allowance
        self.assertEqual(S.usage_report([]), ["no Vercel Functions rows in the billing data"])

    def test_caller_kinds_never_echo_a_browser_user_agent(self):
        self.assertEqual(S.caller("Python-urllib/3.12"), "python urllib (Forge jobs)")
        self.assertEqual(S.caller("node"), "node or lh CLI (Forge jobs)")
        self.assertEqual(S.caller("Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"),
                         "bot or scanner: Googlebot")
        self.assertEqual(S.caller("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Safari/604.1"), "browser")
        self.assertEqual(S.caller("curl/8.5.0"), "bot or scanner: curl")
        self.assertEqual(S.caller(""), "no user agent")
        for ua in ("alex.duff@example.com-script/1.0", "scanner-alex@example.com", "bot-0412345678/1"):
            self.assertNotIn("@", S.caller(ua)); self.assertNotIn("0412345678", S.caller(ua))

    def test_request_report_counts_and_redacts(self):
        ev = [{"type": "stdout", "payload": {"proxy": {"timestamp": 1766620800000 + i * 1000, "method": "GET",
               "path": "/wp-admin/x.php?u=a@b.co", "statusCode": 404, "userAgent": ["zgrab/0.x"]}}} for i in range(3)]
        ev.append({"type": "stdout", "payload": {"proxy": {"timestamp": 1766620900000, "method": "GET",
                   "path": "/me@mail.example.org/x", "statusCode": 200, "userAgent": "Python-urllib/3.12"}}})
        ev.append("not a dict")
        text = "\n".join(S.request_report(ev))
        self.assertIn("4 requests", text)
        self.assertIn("    3  bot or scanner: zgrab", text)
        self.assertIn("    3  GET /wp-admin/x.php", text)
        self.assertNotIn("a@b.co", text)
        self.assertNotIn("me@mail", text)                       # an email in a path segment is redacted
        self.assertIn("python urllib (Forge jobs)", text)       # a user agent given as a string, not a list
        self.assertIn("no request records", S.request_report([{"type": "command"}])[0])

    def test_stream_reopens_after_a_quiet_timeout(self):
        import http.client
        opened = []
        class R:
            def __init__(self, lines, exc): self.lines, self.exc = lines, exc
            def readline(self):
                if self.lines: return self.lines.pop(0)
                raise self.exc
            def __enter__(self): return self
            def __exit__(self, *a): return False
        a = json.dumps({"rowId": "a", "requestPath": "/signin", "responseStatusCode": 200}).encode() + b"\n"
        n = json.dumps({"requestPath": "/x", "responseStatusCode": 500, "level": "error"}).encode() + b"\n"
        script = [R([a, n], OSError("cannot read from timed out object")),
                  R([a, n], http.client.IncompleteRead(b"")), R([], OSError("quiet"))]
        clock = {"t": 0.0}
        def fake(req, timeout=0):
            opened.append(1); clock["t"] += 1
            return script[min(len(opened), len(script)) - 1]
        with unittest.mock.patch.object(S.urllib.request, "urlopen", fake), \
             unittest.mock.patch.object(S.time, "time", lambda: clock["t"]), \
             unittest.mock.patch.object(S.time, "sleep", lambda x: None):
            seen, paths, rows, err = S.stream_logs("t", "/x", 100)
        self.assertEqual(len(opened), 40)            # reopened (capped), never crashed
        self.assertEqual(seen, 3)                    # row "a" counts once; records without a rowId all count
        self.assertEqual(len(rows), 2)               # both 500s are kept as error rows
        self.assertEqual(err, "OSError")

    def test_stream_stops_on_http_error(self):
        def fake(req, timeout=0):
            raise S.urllib.error.HTTPError("u", 403, "forbidden", {}, None)
        with unittest.mock.patch.object(S.urllib.request, "urlopen", fake):
            self.assertEqual(S.stream_logs("t", "/x", 30)[3], "HTTP 403")

    def test_logs_never_creates_a_project(self):
        os.environ["VERCEL_API_KEY"] = "t"
        calls = []
        def fake(base, path, token, method="GET", body=None):
            calls.append(method)
            return 404, {}
        with unittest.mock.patch.object(S, "call", fake), self.assertRaises(SystemExit):
            S.main(["logs", "5"])
        self.assertEqual(calls, ["GET"])

    def test_charges_parses_jsonl_and_degrades(self):
        S.TEAM = "team_x"
        seen = []
        class R:
            def read(self): return b'{"a": 1}\nnot json\n{"b": 2}\n'
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with unittest.mock.patch.object(S.urllib.request, "urlopen", lambda req, timeout=0: seen.append(req.full_url) or R()):
            st, rows = S.charges("t")
        self.assertEqual((st, rows), (200, [{"a": 1}, {"b": 2}]))
        self.assertEqual(seen[0].count("teamId=team_x"), 1)
        self.assertRegex(seen[0], r"from=\d{4}-\d\d-\d\dT00:00:00\.000Z&to=")
        def boom(req, timeout=0): raise S.urllib.error.URLError("down")
        with unittest.mock.patch.object(S.urllib.request, "urlopen", boom):
            self.assertEqual(S.charges("t"), (0, []))
        with unittest.mock.patch.object(S, "call", lambda *a, **k: (_ for _ in ()).throw(ValueError("ndjson"))):
            self.assertEqual(S.deployment_events("t", "d"), (0, []))
        with unittest.mock.patch.object(S, "call", lambda *a, **k: (200, {"not": "a list"})):
            self.assertEqual(S.deployment_events("t", "d"), (200, []))


if __name__ == "__main__":
    unittest.main()
