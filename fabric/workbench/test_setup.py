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


    def test_log_rows_keep_errors_and_print_no_free_text(self):
        self.assertIsNone(S.log_row({"level": "info", "responseStatusCode": 200, "message": "ok"}))
        line = S.log_row({"level": "error", "requestMethod": "POST", "requestPath": "/trpc/x?input=secret",
                          "responseStatusCode": 500, "timestampInMs": 1766620800000,
                          "message": "boom for someone@example.com at forge-abc-team.vercel.app ip 10.1.2.3 "
                                     "tok " + "a" * 40 + " see https://x.y/z"})
        self.assertEqual(line, "00:00:00 error POST api (/trpc) 500")   # fixed fields only, never the message
        self.assertEqual(S.log_row({"level": "error\x1b[31m", "requestMethod": "X", "requestPath": "/invite/tok3n",
                                    "responseStatusCode": 404, "timestampInMs": float("nan")}), "??:??:?? ? ? app pages 404")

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

    def cpu(self, q, unit, day, project, svc="Fluid Active CPU"):
        return {"x_ServiceCategory": "Vercel Functions", "ServiceName": svc, "ConsumedUnit": unit, "ConsumedQuantity": q,
                "ChargeCategory": "Usage", "ChargePeriodStart": day + "T08:00:00.000Z", "Tags": {"ProjectName": project}}

    def test_usage_report_normalises_units_and_names_only_this_project(self):
        rows = [self.cpu(1, "Hours", "2026-12-20", S.PROJECT), self.cpu(60, "Seconds", "2026-12-20", S.PROJECT),
                self.cpu(1800000, "Milliseconds", "2026-12-22", S.PROJECT), self.cpu(1.0, "Hours", "2026-12-22", "private-site"),
                self.cpu(5, "Furlongs", "2026-12-22", S.PROJECT),
                self.cpu(10, "Invocations", "2026-12-22", S.PROJECT, svc="Function Invocations"),
                {"x_ServiceCategory": "Vercel Delivery Network", "ServiceName": "Edge Requests", "ConsumedQuantity": 9}]
        text = "\n".join(S.usage_report(rows, today="2026-12-23"))
        self.assertNotIn("private-site", text)
        self.assertIn("other project 1", text)
        self.assertIn("2026-12-20                 1.017", text)          # 1 h + 60 s, in hours
        self.assertRegex(text, r"2026-12-21 +no row +no row")             # a missing day is not zero
        self.assertIn("forge-workbench 1.517 h, other project 1 1.000 h; all projects 2.517 h of 4 h", text)
        self.assertIn("not counted: 1 rows of Fluid Active CPU: unknown unit", text)
        self.assertNotIn("Furlongs", text)
        self.assertIn("INCOMPLETE", text)
        self.assertIn("Function Invocations", text)
        self.assertNotIn("Edge Requests", text)
        self.assertIn("no Vercel Functions rows", S.usage_report([])[0])

    def test_caller_and_route_are_fixed_categories(self):
        cases = {"Python-urllib/3.12": "python urllib", "node": "node", "Mozilla/5.0 (compatible; Googlebot/2.1)":
                 "search or AI crawler", "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)": "browser",
                 "curl/8.5.0": "scanner or script tool", "": "no user agent", "scanner-demo@example.test": "scanner",
                 "alex.duff@example.com-script/1.0": "other", "x\x1b[2J": "other"}
        for ua, want in cases.items():
            self.assertTrue(S.caller(ua).startswith(want), (ua, S.caller(ua)))
        kinds = {S.caller(u) for u in cases} | {S.caller(["Mozilla/5.0 (X11; Linux)"]), S.caller(None), S.caller(3)}
        for k in kinds:
            self.assertNotRegex(k, r"@|example|demo|duff|\x1b")
        for p, want in {"/invite/demo-short-token": "app pages", "/user/demo%40example.test": "other path",
                        "/wp-login.php": "scanner-style", "/.env": "scanner-style", "/": "root", None: "root",
                        "/_next/static/x.js": "next assets", "/signin?next=/a@b": "sign-in page"}.items():
            self.assertTrue(S.route(p).startswith(want), (p, S.route(p)))

    def test_request_report_counts_guards_types_and_says_partial(self):
        ev = [{"payload": {"proxy": {"timestamp": 1766620800000 + i * 1000, "method": "GET",
               "path": "/wp-admin/x.php", "statusCode": 404, "userAgent": ["zgrab/0.x"]}}} for i in range(3)]
        ev += [{"payload": {"proxy": {"timestamp": 1766620900000, "method": "GET", "path": "/me@mail.example.org/x",
                "statusCode": 200, "userAgent": "Python-urllib/3.12"}}}, {"payload": "text"}, "not a dict",
               {"payload": {"proxy": "x"}}]
        text = "\n".join(S.request_report(200, ev, True))
        self.assertIn(": 4 from", text)
        self.assertIn("partial", text)
        self.assertIn("    3  scanner or script tool", text)
        self.assertIn("    3  GET scanner-style path", text)
        self.assertNotIn("mail.example", text)
        self.assertIn("an empty sample, not zero traffic", S.request_report(200, [{"type": "command"}], False)[0])
        self.assertIn("unavailable (HTTP 403)", S.request_report(403, [], False)[0])

    def test_stream_reopens_backs_off_and_counts(self):
        import http.client
        opened, slept = [], []
        class R:
            def __init__(self, lines, exc): self.lines, self.exc = lines, exc
            def read1(self, n=-1):
                if self.lines: return self.lines.pop(0)
                if self.exc: raise self.exc
                return b""
            def __enter__(self): return self
            def __exit__(self, *a): return False
        a = json.dumps({"rowId": "a", "requestPath": "/signin", "responseStatusCode": 200}).encode() + b"\n"
        n = json.dumps({"requestPath": "/x", "responseStatusCode": 500, "level": "error"}).encode() + b"\n"
        script = [R([a, n], OSError("cannot read from timed out object")), R([a, n], http.client.IncompleteRead(b""))]
        clock = {"t": 0.0}
        def fake(req, timeout=0):
            opened.append(1); clock["t"] += 0.5
            return script[len(opened) - 1] if len(opened) <= len(script) else R([], None)   # then: immediate EOF
        with unittest.mock.patch.object(S.urllib.request, "urlopen", fake), \
             unittest.mock.patch.object(S.time, "monotonic", lambda: clock["t"]), \
             unittest.mock.patch.object(S.time, "sleep", lambda x: slept.append(x) or clock.__setitem__("t", clock["t"] + x)):
            dl = S.Deadline(1000)                                 # built under the fake clock: ends at t=1000
            seen, counts, rows, err = S.stream_logs("t", "/x", 60, dl)
        self.assertGreaterEqual(len(opened), 3)                   # reopened, never crashed
        self.assertEqual(seen, 3)                                 # row "a" once; rows without a rowId all count
        self.assertEqual(len(rows), 2)
        self.assertEqual(max(slept), 4.0)                         # immediate EOFs back off 1, 2, 4, 4 s
        self.assertLessEqual(clock["t"], 61)                      # inside the window

    def test_stream_stops_on_http_error(self):
        def fake(req, timeout=0):
            raise S.urllib.error.HTTPError("u", 403, "forbidden", {}, None)
        dl = S.Deadline(100)
        with unittest.mock.patch.object(S.urllib.request, "urlopen", fake):
            self.assertEqual(S.stream_logs("t", "/x", 30, dl)[3], "HTTP 403")

    def test_logs_never_creates_a_project(self):
        os.environ["VERCEL_API_KEY"] = "t"
        calls = []
        def fake(base, path, token, method="GET", body=None):
            calls.append(method)
            return 404, {}
        with unittest.mock.patch.object(S, "call", fake), self.assertRaises(SystemExit):
            S.main(["logs", "5"])
        self.assertEqual(S.signal.alarm(0), 0)    # main() arms no alarm: only the script entry point does
        self.assertEqual(calls, ["GET"])
        S.CALL_TIMEOUT = 60

    def test_get_raw_team_limit_and_degrade(self):
        S.TEAM = "team_x"
        seen = []
        class R:
            status = 200
            def __init__(self): self.data = [b'{"a": 1}\nnot json\n', b'{"b": 2}\n' * 10, b""]
            def read1(self, n=-1): return self.data.pop(0)
            def __enter__(self): return self
            def __exit__(self, *a): return False
        dl = S.Deadline(100)
        with unittest.mock.patch.object(S.urllib.request, "urlopen", lambda req, timeout=0: seen.append(req.full_url) or R()):
            st, rows, cut = S.charges("t", dl)
        self.assertEqual((st, rows[:2], cut), (200, [{"a": 1}, {"b": 2}], True))   # 'not json' makes it partial
        self.assertEqual(seen[0].count("teamId=team_x"), 1)
        self.assertRegex(seen[0], r"from=\d{4}-\d\d-\d\dT00:00:00\.000Z&to=")
        with unittest.mock.patch.object(S.urllib.request, "urlopen", lambda req, timeout=0: R()):
            st, text, cut = S.get_raw("/x", "t", dl, limit=20)
        self.assertTrue(cut)
        self.assertEqual(len(text), 20)
        def boom(req, timeout=0): raise S.urllib.error.URLError("down")
        with unittest.mock.patch.object(S.urllib.request, "urlopen", boom):
            self.assertEqual(S.charges("t", dl), (0, [], False))
        expired = S.Deadline(0)
        self.assertEqual(S.get_raw("/x", "t", expired), (0, "", False))   # no budget: no request at all
        with unittest.mock.patch.object(S, "get_raw", lambda *a, **k: (200, "[1, {\"payload\": {}}]", False)):
            self.assertEqual(S.deployment_events("t", "d", dl), (200, [{"payload": {}}], True))   # dropped item
        with unittest.mock.patch.object(S, "get_raw", lambda *a, **k: (200, '{"payload": {}}', False)):
            self.assertEqual(S.deployment_events("t", "d", dl), (200, [{"payload": {}}], False))  # one-event stream
        with unittest.mock.patch.object(S, "get_raw", lambda *a, **k: (200, '"text"', False)):
            self.assertEqual(S.deployment_events("t", "d", dl), (200, [], True))
        with unittest.mock.patch.object(S, "get_raw", lambda *a, **k: (200, '{"x": 1}\n{"y": 2}\n', False)):
            self.assertEqual(S.deployment_events("t", "d", dl)[1], [{"x": 1}, {"y": 2}])   # the stream variant

    def test_bad_billing_and_request_data_degrade(self):
        rows = [self.cpu(0.5, "Hours", "2026-12-20", S.PROJECT), self.cpu(1, "Hours", "", S.PROJECT),
                self.cpu(1, "Hours", "Dec 20 2026", S.PROJECT), self.cpu(1, "Hours", "1971-01-01", S.PROJECT),
                self.cpu(float("nan"), "Hours", "2026-12-21", S.PROJECT), self.cpu(True, "Hours", "2026-12-21", S.PROJECT),
                self.cpu("2", "Hours", "2026-12-21", S.PROJECT), {**self.cpu(1, "Hours", "2026-12-21", S.PROJECT),
                "ChargePeriodStart": None}, {**self.cpu(9, "Hours", "2026-12-21", S.PROJECT), "ChargeCategory": "Purchase"}]
        out = S.usage_report(rows, today="2026-12-23")
        text = "\n".join(out)
        self.assertLess(len(out), 12)                                   # 1971 does not print 20,000 rows
        self.assertIn("all projects 0.500 h of 4 h", text)
        self.assertIn("4 rows of Fluid Active CPU: day missing or outside the window", text)
        self.assertIn("3 rows of Fluid Active CPU: no usable quantity", text)
        self.assertNotIn("nan", text)
        only_bad = S.usage_report([self.cpu(1, "Hours", "", S.PROJECT)], today="2026-12-23")
        self.assertIn("no countable Fluid Active CPU rows", only_bad[0])
        self.assertIn("INCOMPLETE", only_bad[-1])
        ev = [{"payload": {"proxy": {"timestamp": v, "path": "/"}}} for v in ("1766620800000", float("inf"), None, 5)]
        self.assertIn("none among 4", S.request_report(200, ev, False)[0])

    def test_logs_rejects_odd_deployment_lists(self):
        S.TEAM = None
        for body in ('{"deployments": {"0": 1}}', '[1]', '{"deployments": [{"uid": "../x"}]}'):
            with unittest.mock.patch.object(S, "get_raw", lambda *a, b=body, **k: (200, b, False) if "/v6/" in a[0]
                                            else (200, "", False)), self.assertRaises(SystemExit):
                S.logs("t", "p", ["logs", "1"])

    def test_slow_drip_stream_stops_at_the_window(self):
        clock = {"t": 0.0}
        class Drip:
            def read1(self, n=-1):
                clock["t"] += 0.5
                return b"x"
        with unittest.mock.patch.object(S.time, "monotonic", lambda: clock["t"]):
            got = list(S.lines(Drip(), end=5.0))
        self.assertEqual(got, [])
        self.assertLessEqual(clock["t"], 5.5)

    def test_billing_labels_are_fixed_names(self):
        rows = [self.cpu(1, "demo-secret@example.test", "2026-12-20", S.PROJECT),
                self.cpu(2, "Invocations", "2026-12-20", S.PROJECT, svc="Function Invocations x@y.z"),
                self.cpu(3, "k@k.k", "2026-12-20", S.PROJECT, svc="Weird demo-secret@example.test product")]
        text = "\n".join(S.usage_report(rows, today="2026-12-23"))
        self.assertNotIn("@", text)
        self.assertNotIn("demo-secret", text)
        self.assertNotIn("Function Invocations", text)   # not the exact name: numbered, not trusted
        self.assertIn("other Functions product 1", text)
        self.assertIn("unknown unit", text)

    def test_distinct_products_and_units_are_never_summed_together(self):
        rows = [self.cpu(100, "Invocations", "2026-12-20", S.PROJECT, svc="Middleware Invocations"),
                self.cpu(5, "Invocations", "2026-12-20", S.PROJECT, svc="Function Invocations"),
                self.cpu(7, "widgets", "2026-12-20", S.PROJECT, svc="Thing A"),
                self.cpu(11, "gizmos", "2026-12-20", S.PROJECT, svc="Thing B"),
                self.cpu(2, "Hours", "2026-12-20", S.PROJECT, svc="Edge Active CPU"),
                self.cpu(3, "GB-Hrs", "2026-12-20", S.PROJECT),
                {**self.cpu(9, "Hours", "2026-12-20", S.PROJECT, svc="Active CPU"), "x_ServiceCategory": "Edge"},
                {**self.cpu(9, "Hours", "2026-12-20", S.PROJECT, svc="Build CPU"), "x_ServiceCategory": "Builds"}]
        text = "\n".join(S.usage_report(rows, today="2026-12-23"))
        self.assertRegex(text, r"Function Invocations +forge-workbench +5\.000 invocations")
        self.assertRegex(text, r"other Functions product \d +forge-workbench +100\.000 invocations")
        self.assertRegex(text, r"7\.000 unknown unit \d")
        self.assertRegex(text, r"11\.000 unknown unit \d")
        self.assertIn("a CPU product this report does not recognise", text)   # Edge Active CPU is not summed
        self.assertIn("no countable Fluid Active CPU rows", text)              # the GB-Hrs CPU row is not counted
        self.assertIn("2 CPU rows outside Vercel Functions", text)            # Edge and Build CPU: never summed
        self.assertIn("INCOMPLETE", text)

    def test_stream_ignores_unhashable_row_ids(self):
        class R:
            def __init__(self): self.data = [json.dumps({"rowId": {}, "requestPath": "/"}).encode() + b"\n",
                                             json.dumps({"rowId": [1], "requestPath": "/"}).encode() + b"\n", b""]
            def read1(self, n=-1): return self.data.pop(0)
            def __enter__(self): return self
            def __exit__(self, *a): return False
        clock = {"t": 0.0}
        def fake(req, timeout=0):
            clock["t"] += 50
            return R()
        with unittest.mock.patch.object(S.urllib.request, "urlopen", fake), \
             unittest.mock.patch.object(S.time, "monotonic", lambda: clock["t"]), \
             unittest.mock.patch.object(S.time, "sleep", lambda x: None):
            seen = S.stream_logs("t", "/x", 60, S.Deadline(1000))[0]
        self.assertEqual(seen, 2)


if __name__ == "__main__":
    unittest.main()
