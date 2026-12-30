"""Offline tests for the router's pass rule (audit Q14) and secret scrub (audit Q52). No network, no keys.

Run: python3 -m unittest -v router/test_router.py   (from the repo root)
"""
import json, os, subprocess, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decisions_route, engines, probe  # noqa: E402


def rec(engine, model, exact=None, ok=True, **kw):
    r = {"engine": engine, "model": model, "ok": ok}
    if exact is not None:
        r["exact"] = exact
    r.update(kw)
    return r


OR = ("openrouter", "nvidia/nemotron-3.5-super-vl:free")
CF = ("cloudflare", "@cf/meta/llama-4-scout-17b-16e-instruct")


class Verdict(unittest.TestCase):
    def test_both_required_exact_passes(self):
        self.assertEqual(probe.verdict([rec(*OR, exact=True), rec(*CF, exact=True)]), 0)

    def test_optional_failures_do_not_fail_the_run(self):
        recs = [rec(*OR, exact=True), rec(*CF, exact=True),
                rec("gemini", "models/gemini-4-argon", exact=False, ok=False, error="429"),
                rec("nvidia", "moonshotai/kimi-k2.6", exact=False),
                rec("env", "GEMINI_API_KEY", ok=False, error="secret not set")]
        self.assertEqual(probe.verdict(recs), 0)

    # refusals: each of these must fail the run
    def test_required_wrong_answer_fails(self):
        self.assertEqual(probe.verdict([rec(*OR, exact=True), rec(*CF, exact=False)]), 1)

    def test_required_missing_exact_field_fails(self):
        self.assertEqual(probe.verdict([rec(*OR, exact=True), rec(*CF)]), 1)

    def test_required_secret_missing_fails(self):
        for k in probe.REQUIRED_SECRETS:
            with self.subTest(secret=k):
                self.assertEqual(probe.verdict([rec(*OR, exact=True), rec(*CF, exact=True),
                                                rec("env", k, ok=False, error="secret not set")]), 1)

    def test_no_required_call_fails(self):
        self.assertEqual(probe.verdict([]), 1)
        self.assertEqual(probe.verdict([rec("gemini", "models/gemini-3.8-flash", exact=True)]), 1)

    def test_only_env_records_fail(self):
        self.assertEqual(probe.verdict([rec("env", "OPENROUTER_API_KEY", ok=False, error="secret not set")]), 1)

    def test_required_is_an_allowlist(self):
        self.assertTrue(probe.required(rec(*OR)))
        self.assertTrue(probe.required(rec("env", "CLOUDFLARE_ACCOUNT_ID", ok=False)))
        for r in (rec("gemini", "x"), rec("nvidia", "x"), rec("env", "GEMINI_API_KEY", ok=False), rec("unknown", "x")):
            self.assertFalse(probe.required(r), r)


class ProbeDocstring(unittest.TestCase):
    def test_f048_cost_mentions_probe_compat_calls(self):
        doc = probe.__doc__ or ""
        self.assertIn("probe_compat()", doc)
        self.assertIn("per keyed OpenAI-compatible pool", doc)
        self.assertIn("up-to-4 candidate calls", doc)


class Transport(unittest.TestCase):
    def test_every_request_names_its_agent(self):
        # Groq's Cloudflare front refuses the default Python-urllib agent with 403 / 1010 (2026-11-18)
        import urllib.request
        seen = []
        def fake(req, timeout=None):
            seen.append(req.get_header("User-agent"))
            raise OSError("offline")
        with mock.patch.object(urllib.request, "urlopen", fake), mock.patch.dict(os.environ, {"GROQ_API_KEY": "k"}):
            engines._get("https://example.invalid/", {})
            engines.compat_models("groq")
        self.assertEqual(seen, [engines.UA, engines.UA])

    def test_xai_key_is_scrubbed(self):
        self.assertIn("XAI_API_KEY", engines.SECRET_ENVS)


class Scrub(unittest.TestCase):
    NAMES = ("CLOUDFLARE_ACCOUNT_ID", "NARA_BASE_URL", "CROWLLM_BASE_URL", "OPENROUTER_API_KEY", "CLOUDFLARE_API_TOKEN")

    def test_q52_names_are_scrubbed(self):
        for k in self.NAMES:
            self.assertIn(k, engines.SECRET_ENVS)

    def test_values_never_reach_the_text(self):
        env = {"CLOUDFLARE_ACCOUNT_ID": "0123abcd4567ef", "NARA_BASE_URL": "https://nara.example.invalid/v1",
               "CROWLLM_BASE_URL": "https://crow.example.invalid/api", "OPENROUTER_API_KEY": "sk-or-v1-deadbeefcafe"}
        text = ("POST https://api.cloudflare.com/client/v4/accounts/0123abcd4567ef/ai/run failed; "
                "base https://nara.example.invalid/v1 and https://crow.example.invalid/api; key sk-or-v1-deadbeefcafe")
        with mock.patch.dict(os.environ, env):
            out = engines._scrub(text)
        for v in env.values():
            self.assertNotIn(v, out)
        self.assertEqual(out.count("***"), 4)

    def test_f043_secret_across_the_cut_is_scrubbed(self):
        """GLM F043: truncating to 600 before scrubbing left a key fragment that the replace could not match."""
        import io, urllib.error, urllib.request
        key = "sk-or-v1-" + "a1b2c3d4" * 6
        body = ("x" * 580 + key + " tail").encode()
        def fake(req, timeout=None):
            raise urllib.error.HTTPError("https://e.invalid", 401, "no", {}, io.BytesIO(body))
        with mock.patch.object(urllib.request, "urlopen", fake), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": key}):
            st, j = engines._send(urllib.request.Request("https://e.invalid"))
        self.assertEqual(st, 401)
        self.assertNotIn(key[:20], j["_error"])

    def test_f042_no_env_switch_for_paid(self):
        with mock.patch.dict(os.environ, {"ROUTER_ALLOW_PAID": "1", "OPENROUTER_API_KEY": "k"}):
            with self.assertRaisesRegex(ValueError, "refusing paid"):
                engines.call("openrouter", "z-ai/glm-5.3-flash", "hi")

    def test_paid_empty_reply_retries_without_that_provider(self):
        replies = [(200, {"provider": "Cohere", "choices": [{"message": {"content": None}}]}),
                   (200, {"provider": "Other", "choices": [{"message": {"content": "ok"}}], "usage": {}})]
        seen = []
        def fake(url, body, headers):
            seen.append(body.get("provider"))
            return replies.pop(0)
        with mock.patch.object(engines, "_post", fake), mock.patch.object(engines, "paid_guard"), \
                mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k", "ROUTER_USAGE_LOG": os.devnull, "ROUTER_PAID_CALLS": "openrouter_paid:2"}), \
                mock.patch.object(engines, "_PAID_USED", {}):
            r = engines.call("openrouter", "deepseek/x", "hi", allow_paid=True)
        self.assertEqual((r["text"], seen), ("ok", [None, {"ignore": ["Cohere"]}]))

    def test_f039_paid_logged_as_paid_pool(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "u.jsonl")
            with mock.patch.object(engines, "_post", return_value=(200, {"choices": [{"message": {"content": "ok"}}]})), \
                    mock.patch.object(engines, "paid_guard"), \
                    mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k", "ROUTER_USAGE_LOG": log, "ROUTER_PAID_CALLS": "openrouter_paid:2"}), \
                    mock.patch.object(engines, "_PAID_USED", {}):
                r = engines.call("openrouter", "z-ai/glm-5.3-flash", "hi", allow_paid=True)
            self.assertEqual(r["engine"], "openrouter_paid")
            self.assertEqual(json.loads(open(log).read())["engine"], "openrouter_paid")

    def test_empty_and_none_pass_through(self):
        self.assertIsNone(engines._scrub(None))
        self.assertEqual(engines._scrub(""), "")




class DecisionsScrub(unittest.TestCase):
    def test_f045_http_error_body_is_scrubbed_in_json_and_stdout(self):
        import contextlib, io, tempfile, urllib.error, urllib.request
        key = "sk-or-v1-" + "f045deadbeef" * 4
        body = ("provider refused: key=" + key + " please retry").encode()

        def fake(req, timeout=None):
            raise urllib.error.HTTPError("https://openrouter.ai/api/alpha/decisions", 401, "no", {}, io.BytesIO(body))

        with tempfile.TemporaryDirectory() as d:
            cases = os.path.join(d, "cases.json")
            out = os.path.join(d, "out.json")
            with open(cases, "w") as f:
                json.dump([{"id": "case-1", "expect": "confirm", "state": "state"}], f)
            buf = io.StringIO()
            with mock.patch.object(decisions_route.urllib.request, "urlopen", fake), \
                    mock.patch.object(decisions_route.time, "sleep", lambda s: None), \
                    mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": key}), \
                    contextlib.redirect_stdout(buf):
                decisions_route.main("test/model", cases, out)
            text = open(out).read()
            printed = buf.getvalue()

        self.assertNotIn(key, text)
        self.assertNotIn(key, printed)
        self.assertIn("***", text)
        self.assertIn("***", printed)
        result = json.loads(text)["results"][0]
        self.assertEqual(result["status"], 401)
        self.assertIn("***", result["raw"]["error"])


class SpendCaps(unittest.TestCase):
    """Queue P4: a paid pool is refused before any request unless listed, within per-call caps, logged and under the daily cap."""

    def setUp(self):
        import tempfile, urllib.request
        self.d = tempfile.mkdtemp()
        self.log = os.path.join(self.d, "usage.jsonl")
        self.sent = []
        def fake(req, timeout=None):
            self.sent.append(req.full_url)
            raise OSError("offline")
        self.p = mock.patch.object(urllib.request, "urlopen", fake)
        self.p.start()

    def tearDown(self):
        self.p.stop()

    def env(self, **kw):
        base = {"CEREBRAS_API_KEY": "k", "XAI_API_KEY": "k", "GEMINI_API_KEY": "k"}
        base.update(kw)
        return mock.patch.dict(os.environ, base, clear=False)

    def test_unlisted_pool_is_refused_before_sending(self):
        with self.env(ROUTER_PAID_POOLS="", ROUTER_USAGE_LOG=self.log):
            for e, m in (("cerebras", "gpt-oss-120b"), ("xai", "grok-mini")):
                with self.assertRaises(engines.Refused):
                    engines.compat_call(e, m, "hi")
            with self.assertRaises(engines.Refused):
                engines.call("gemini", "models/gemini-3.5-flash", "hi")
        self.assertEqual(self.sent, [])

    def test_over_per_call_cap_is_refused(self):
        with self.env(ROUTER_PAID_POOLS="cerebras", ROUTER_USAGE_LOG=self.log):
            with self.assertRaises(engines.Refused):
                engines.compat_call("cerebras", "m", "hi", max_tokens=engines.PAID["cerebras"]["max_tokens"] + 1)
            with self.assertRaises(engines.Refused):
                engines.compat_call("cerebras", "m", "x" * (engines.PAID["cerebras"]["prompt_chars"] + 1))
        self.assertEqual(self.sent, [])

    def test_prompt_over_declared_input_limit_is_refused(self):
        with self.env(ROUTER_PAID_POOLS="cerebras", ROUTER_USAGE_LOG=self.log), \
                mock.patch.dict(engines.PAID_INPUT_LIMITS, {"cerebras": 10}):
            with self.assertRaises(engines.Refused):
                engines.paid_guard("cerebras", 11, 10)
            engines.paid_guard("cerebras", 10, 10)

    def test_no_log_means_refused(self):
        with self.env(ROUTER_PAID_POOLS="cerebras"):
            os.environ.pop("ROUTER_USAGE_LOG", None)
            with self.assertRaises(engines.Refused):
                engines.compat_call("cerebras", "m", "hi")
        self.assertEqual(self.sent, [])

    def test_daily_cap_counts_logged_calls_and_refuses_at_the_cap(self):
        import json, time
        day = time.strftime("%Y-%m-%dT00:00:01Z", time.gmtime())
        cap = engines.PAID["xai"]["calls_per_day"]
        with open(self.log, "w") as f:
            for _ in range(cap - 1):
                f.write(json.dumps({"t": day, "engine": "xai"}) + "\n")
            f.write(json.dumps({"t": "2000-01-01T00:00:00Z", "engine": "xai"}) + "\n")   # another day: not counted
            f.write(json.dumps({"t": day, "engine": "cerebras"}) + "\n")                 # another pool: not counted
        with self.env(ROUTER_PAID_POOLS="xai", ROUTER_USAGE_LOG=self.log):
            engines.compat_call("xai", "m", "hi")          # call number cap: allowed, sent, logged
            self.assertEqual(len(self.sent), 1)
            with self.assertRaises(engines.Refused):       # call number cap + 1: refused before sending
                engines.compat_call("xai", "m", "hi")
        self.assertEqual(len(self.sent), 1)
        last = json.loads(open(self.log).read().splitlines()[-1])
        self.assertEqual((last["engine"], last["ok"]), ("xai", False))
        self.assertNotIn("text", last)                     # the log keeps no prompt or reply text

    def test_free_pools_are_not_capped_and_are_logged(self):
        with self.env(ROUTER_PAID_POOLS="", ROUTER_USAGE_LOG=self.log, NVIDIA_API_KEY="k"):
            engines.compat_call("nvidia", "m", "x" * 100000, max_tokens=16000)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(open(self.log).read().splitlines()), 1)


class ProbeUnderCaps(unittest.TestCase):
    def test_a_refused_paid_pool_is_a_record_not_a_crash(self):
        import urllib.request
        def fake(req, timeout=None):
            raise OSError("offline")
        env = {"XAI_API_KEY": "k", "ROUTER_PAID_POOLS": ""}
        with mock.patch.object(urllib.request, "urlopen", fake), mock.patch.dict(os.environ, env), \
             mock.patch.object(probe, "compat_models", lambda n: (200, ["grok-mini"], {})), \
             mock.patch.object(probe, "OPENAI_COMPAT", {"xai": engines.OPENAI_COMPAT["xai"]}):
            recs = probe.probe_compat()
        calls = [r for r in recs if r["model"] != "models.list"]
        self.assertTrue(calls and all(not r["ok"] for r in calls), recs)
        self.assertTrue(any("refused by spend cap" in (r.get("error") or "") for r in recs), recs)



class PaidAllowance(unittest.TestCase):
    """Audit 2026-11-21 (R3 F1): paid requests are capped where they are made, at the run's allowance; none set means none."""
    def test_anthropic(self):
        sent = []
        with mock.patch.object(engines, "_post", lambda u, b, h: sent.append(1) or (200, {"content": [{"type": "text", "text": "ok"}], "usage": {}})), \
                mock.patch.object(engines, "_PAID_USED", {}), mock.patch.dict(os.environ, {"CLAUDE_API_KEY": "k", "ROUTER_PAID_CALLS": ""}):
            self.assertFalse(engines.anthropic_call("claude-haiku-5-5", "hi")["ok"])   # no allowance set: refused, not sent
            self.assertEqual(sent, [])
        with mock.patch.object(engines, "_post", lambda u, b, h: sent.append(1) or (200, {"content": [{"type": "text", "text": "ok"}], "usage": {}})), \
                mock.patch.object(engines, "_PAID_USED", {}), mock.patch.dict(os.environ, {"CLAUDE_API_KEY": "k", "ROUTER_PAID_CALLS": "anthropic:2"}):
            oks = [engines.anthropic_call("claude-haiku-5-5", "hi")["ok"] for _ in range(3)]
        self.assertEqual((oks, len(sent)), ([True, True, False], 2))

    def test_openrouter_retry_counts(self):
        replies = [(200, {"provider": "C", "choices": [{"message": {"content": ""}}], "usage": {"cost": 0.004}})] * 3
        sent = []
        with mock.patch.object(engines, "_post", lambda u, b, h: sent.append(1) or replies[0]), mock.patch.object(engines, "paid_guard"), \
                mock.patch.object(engines, "_PAID_USED", {}), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k", "ROUTER_PAID_CALLS": "openrouter_paid:1"}):
            engines.call("openrouter", "deepseek/x", "hi", allow_paid=True)   # the empty reply would retry: no allowance left
            r = engines.call("openrouter", "deepseek/x", "hi", allow_paid=True)
        self.assertEqual((len(sent), r["ok"]), (1, False))

    def test_free_models_need_no_allowance(self):
        with mock.patch.object(engines, "_post", lambda u, b, h: (200, {"choices": [{"message": {"content": "ok"}}]})), \
                mock.patch.object(engines, "_PAID_USED", {}), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k", "ROUTER_PAID_CALLS": ""}):
            self.assertEqual(engines.call("openrouter", "x/y:free", "hi")["text"], "ok")

class SlotsCalibration(unittest.TestCase):
    def test_override_returns_exactly_that_filler(self):
        from router.slots import chain
        out = chain("drafter", override=("cloudflare", "@cf/openai/gpt-oss-120b"))
        self.assertEqual(out, [("cloudflare", "@cf/openai/gpt-oss-120b")])

    def test_with_registry_sorts_by_score_descending(self):
        from router.slots import chain, SLOTS
        base = chain("reader")
        first, second = base[0], base[1]
        key = lambda f: (f"{f[0]}:{f[1]}", "reader")   # the actor key run() records: "pool:model"
        out = chain("reader", calibration={key(first): 1.0, key(second): 5.0})
        self.assertEqual(out[:2], [second, first])
        self.assertEqual(sorted(out), sorted(base))   # a reorder only: nothing added or dropped

    def test_with_no_registry_order_matches_original(self):
        from router.slots import chain, SLOTS
        import os
        paid = os.environ.get("PAID_FALLBACK") == "1"
        self.assertEqual(chain("reader"), [f for f in SLOTS["reader"] if paid or f[0] != "openrouter_paid"])

    def test_ties_keep_original_order(self):
        from router.slots import chain
        base = chain("reader")
        cal = {(f"{f[0]}:{f[1]}", "reader"): 2.0 for f in base}
        self.assertEqual(chain("reader", calibration=cal), base)

    """ITEM K50: run records each fallback try's outcome into the calibration registry."""

    def test_recorded_outcomes_reorder_the_chain(self):
        """#66 + #67 together: what run() records under 'pool:model' is what chain() sorts by."""
        from router.slots import chain
        base = chain("reader")
        scores = {}
        class Reg:
            def record(self, actor, slot_family, ok):
                scores[(actor, slot_family)] = scores.get((actor, slot_family), 0.0) + (1.0 if ok else -1.0)
        Reg().record(f"{base[0][0]}:{base[0][1]}", "reader", False)
        Reg().record(f"{base[1][0]}:{base[1][1]}", "reader", True)
        self.assertEqual(chain("reader", calibration=scores)[0], base[1])

    def test_run_records_failure_then_success(self):
        from router.slots import run
        calls = []

        def fake_ask(pool, model, prompt):
            calls.append((pool, model))
            if len(calls) == 1:
                return {"ok": True, "status": 200, "text": "not json"}   # parses to None
            return {"ok": True, "status": 200, "text": '{"value": 42}'}

        def parse(text):
            import json
            try:
                return json.loads(text)
            except Exception:
                return None

        registry_records = []
        class FakeRegistry:
            def record(self, actor, slot_family, ok):
                registry_records.append((actor, slot_family, ok))

        reg = FakeRegistry()
        got, last, tries = run("drafter", "prompt", fake_ask, parse, registry=reg)

        self.assertEqual(got, {"value": 42})
        self.assertEqual(len(tries), 2)
        self.assertEqual(tries[0]["ok"], False)
        self.assertEqual(tries[1]["ok"], True)
        self.assertEqual(registry_records, [
            ("groq:openai/gpt-oss-120b", "drafter", False),
            ("cloudflare:@cf/openai/gpt-oss-120b", "drafter", True),
        ])

    def test_run_with_none_registry_returns_same_result(self):
        from router.slots import run
        calls = []

        def fake_ask(pool, model, prompt):
            calls.append((pool, model))
            if len(calls) == 1:
                return {"ok": True, "status": 200, "text": "not json"}
            return {"ok": True, "status": 200, "text": '{"value": 42}'}

        def parse(text):
            import json
            try:
                return json.loads(text)
            except Exception:
                return None

        got, last, tries = run("drafter", "prompt", fake_ask, parse, registry=None)

        self.assertEqual(got, {"value": 42})
        self.assertEqual(len(tries), 2)
        self.assertEqual(tries[0]["ok"], False)
        self.assertEqual(tries[1]["ok"], True)


class SchemaResponseFormat(unittest.TestCase):
    """ITEM K93: pure builder for an OpenAI-compatible JSON-schema response_format."""

    def test_returns_exact_shape_for_object_schema(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        got = engines.schema_response_format("answer_schema", schema)
        self.assertEqual(got, {"type": "json_schema", "json_schema": {
            "name": "answer_schema", "schema": schema, "strict": True}})

    def test_bad_name_or_non_dict_schema_raises(self):
        schema = {"type": "object"}
        for name in ("", "Bad", "has space", "dash-name", None):
            with self.assertRaises(ValueError):
                engines.schema_response_format(name, schema)
        for bad in (None, [], "not a dict"):
            with self.assertRaises(ValueError):
                engines.schema_response_format("ok", bad)


class CompatCallSchema(unittest.TestCase):
    """ITEM K102: optional schema argument on compat_call adds response_format only when given."""

    def _run(self, **kw):
        import json
        sent = []

        def fake_send(req):
            sent.append(json.loads(req.data))
            return 200, {"choices": [{"message": {"content": "x"}}], "usage": {}}, {}

        with mock.patch.object(engines, "_send_h", fake_send), \
                mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}):
            engines.compat_call("nvidia", "m", "hi", **kw)
        return sent

    def test_no_schema_sends_no_response_format(self):
        sent = self._run()
        self.assertEqual(len(sent), 1)
        self.assertNotIn("response_format", sent[0])
        # The body has the same keys it had before K102.
        self.assertEqual(sorted(sent[0]), ["max_tokens", "messages", "model"])

    def test_effort_is_sent_only_when_given(self):
        self.assertEqual(self._run(effort="low")[0]["reasoning_effort"], "low")

    def test_schema_adds_response_format_and_invalid_schema_raises_before_sending(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        sent = self._run(schema=("answer_schema", schema))
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["response_format"], {"type": "json_schema", "json_schema": {
            "name": "answer_schema", "schema": schema, "strict": True}})

        # Invalid schema: ValueError before any request is sent (fake_send never runs).
        seen = []

        def fake_send(req):
            seen.append(req)
            return 200, {}, {}

        with mock.patch.object(engines, "_send_h", fake_send), \
                mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}):
            with self.assertRaises(ValueError):
                engines.compat_call("nvidia", "m", "hi", schema=("answer_schema", "not a dict"))
        self.assertEqual(seen, [])


class NonObjectReplyBodies(unittest.TestCase):
    """Backtest 2026-12-29 (blind tests g000, g005, g008, g036, g048): a 200 whose body is a JSON list or null was read with
    .get and raised AttributeError in the caller; it must come back as a failed call with the reason on record."""

    class _Resp:
        def __init__(self, body, ctype="application/json"):
            self.status, self._b, self.headers = 200, body.encode(), {"Content-Type": ctype}
        def read(self):
            return self._b
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def test_compat_call_list_or_null_body(self):
        for body in ("[]", "null", '{"choices": ["x"]}', '{"choices": [{"message": null}]}'):
            with mock.patch.object(engines.urllib.request, "urlopen", lambda *a, **k: self._Resp(body)), \
                    mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}):
                r = engines.compat_call("nvidia", "m", "hi")
            self.assertFalse(r["ok"], body)
            self.assertIsNone(r["text"], body)

    def test_send_turns_a_list_body_into_an_error_record(self):
        with mock.patch.object(engines.urllib.request, "urlopen", lambda *a, **k: self._Resp("[1, 2]")):
            st, j = engines._send(engines.urllib.request.Request("https://example.invalid"))
        self.assertIn("not an object", j["_error"])

    def test_paid_retry_that_fails_is_not_an_answer(self):
        # g008: an empty paid reply, then a failed retry, was recorded as ok=True with no error
        replies = iter([(200, {"choices": [{"message": {"content": ""}}], "provider": "P", "usage": {}}),
                        (0, {"_error": "TimeoutError: timed out"})])
        with mock.patch.object(engines, "_post", lambda *a, **k: next(replies)), \
                mock.patch.object(engines, "paid_slot", lambda pool: True), \
                mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
            r = engines.call("openrouter", "some/paid-model", "hi", allow_paid=True)
        self.assertFalse(r["ok"])
        self.assertIn("timed out", r["error"])

    def test_call_text_that_is_not_a_string_is_not_an_answer(self):
        # agent review of #983: openrouter and cloudflare text, and gemini content, were not type-checked in call()
        cases = [("openrouter", "m:free", {"choices": [{"message": {"content": ["a", "b"]}}]}),
                 ("cloudflare", "@cf/m", {"success": True, "result": {"response": 7}}),
                 ("gemini", "models/m", {"candidates": [{"content": ["x"]}]})]
        env = {"OPENROUTER_API_KEY": "key-or-1", "CLOUDFLARE_ACCOUNT_ID": "acct-cf-1", "CLOUDFLARE_API_TOKEN": "tok-cf-1", "GEMINI_API_KEY": "key-gm-1"}
        for engine, model, body in cases:
            with mock.patch.object(engines, "_post", lambda *a, **k: (200, body)), mock.patch.dict(os.environ, env), \
                    mock.patch.object(engines, "paid_guard", lambda *a: None), mock.patch.object(engines, "log_usage", lambda r: r):
                r = engines.call(engine, model, "hi")
            if engine == "gemini":   # no parts: an empty answer, not a crash
                self.assertEqual(r["text"], "", engine)
            else:
                self.assertFalse(r["ok"], engine)
                self.assertIn("not a string", r["error"], engine)


class CompatCallOpenRouter(unittest.TestCase):
    """The proposer's second model (2026-12-24): OpenRouter through the same call as the other free hosts, for its free models only."""

    def ask(self, model, **kw):
        sent = []

        def fake_send(req):
            sent.append((req.full_url, req.get_header("Authorization"), json.loads(req.data)))
            return 200, {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}}, {}
        with mock.patch.object(engines, "_send_h", fake_send), mock.patch.object(engines, "_stream_h", fake_send), \
                mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k", "ROUTER_PAID_POOLS": "openrouter,openrouter_paid", "ROUTER_PAID_CALLS": "openrouter_paid:9"}):
            try:
                return engines.compat_call("openrouter", model, "hi", **kw), sent
            except engines.Refused:
                return None, sent

    def test_the_proposers_request(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("propose_for_test", os.path.join(os.path.dirname(engines.__file__), "..", "runner", "proposals", "propose.py"))
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        self.assertEqual(P.HOST[P.THIRD], "openrouter")
        r, sent = self.ask(P.THIRD, max_tokens=P.MAX_TOKENS, stream=True, **P.THIRD_ARGS)
        self.assertEqual((r["engine"], r["text"], len(sent)), ("openrouter", "x", 1))   # booked on the free pool; its declared limits let it through
        url, key, body = sent[0]
        self.assertEqual((url, key), ("https://openrouter.ai/api/v1/chat/completions", "Bearer k"))
        self.assertEqual({k: body[k] for k in ("model", "max_tokens", "stream", "reasoning")},
                         {"model": P.THIRD, "max_tokens": 16000, "stream": True, "reasoning": {"effort": "low"}})
        self.assertNotIn("reasoning_effort", body)

    def test_a_model_that_costs_money_is_refused_before_sending(self):
        for model in ("z-ai/glm-5.3-flash", "nvidia/nemotron-3.5-super-vl", "x/y:free:online", ""):
            self.assertEqual(self.ask(model), (None, []), model)

    def test_the_probe_does_not_ask_every_model_there(self):
        self.assertNotIn("openrouter", engines.OPENAI_COMPAT)


class CompatCallStream(unittest.TestCase):
    """engines._stream_h against a local server that behaves like NVIDIA's hosted endpoint: it drops a connection that has
    been silent for CUT seconds, so a plain request for a slow answer never comes back (2026-12-22: 643 calls at 340 s)."""
    CUT = 0.6

    @classmethod
    def setUpClass(cls):
        import http.server, threading, time
        cut = cls.CUT

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                kind = body["messages"][0]["content"]
                if kind == "refused":
                    self.send_response(400); self.end_headers(); self.wfile.write(b'{"detail": "DEGRADED"}'); return
                if not body.get("stream"):
                    time.sleep(cut)   # the answer takes longer than the gateway waits: closed with nothing sent
                    self.close_connection = True; return
                if kind == "plain":   # a server that ignores "stream"
                    out = json.dumps({"choices": [{"message": {"content": "whole"}, "finish_reason": "stop"}], "usage": {"total_tokens": 7}}).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out); return
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                if kind == "odd reasoning":   # not text: only the count may ignore it, the answer still stands
                    self.wfile.write(b'data: {"choices": [{"delta": {"reasoning": 5, "content": "ok"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'); return
                if kind == "queued":   # accepted, never started: keep-alive comments only
                    for _ in range(6):
                        time.sleep(cut / 4); self.wfile.write(b": keep-alive\n\n"); self.wfile.flush()
                    return

                def ev(**c):
                    self.wfile.write(b"data: " + json.dumps({"id": "x", "choices": [dict({"index": 0}, **c)]}).encode() + b"\n\n"); self.wfile.flush()
                ev(delta={"role": "assistant"})
                for _ in range(6):   # 1.5 x CUT in all, never silent for CUT
                    time.sleep(cut / 4)
                    ev(delta={"reasoning" if kind == "slow, other name" else "reasoning_content": "hm"})
                self.wfile.write(b": keep-alive\n\n")
                if kind == "stream error":
                    self.wfile.write(b'data: {"error": {"message": "worker lost"}}\n\n'); return
                ev(delta={"content": "caf\u00e9 "}); ev(delta={"content": "ok"})
                if kind == "cut":   # the forum's case: the stream just ends
                    return
                ev(delta={}, finish_reason="length" if kind == "long" else "stop")
                self.wfile.write(b"data: [DONE]\n\n")
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close()

    def ask(self, kind, stream=True, timeout=30):
        base = (f"http://127.0.0.1:{self.srv.server_port}", "NVIDIA_API_KEY")
        with mock.patch.dict(engines.OPENAI_COMPAT, {"nvidia": base}), mock.patch.object(engines, "TIMEOUT", timeout), \
                mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "stub-0", "no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}):
            return engines.compat_call("nvidia", "m", kind, stream=stream)

    def test_a_slow_answer_is_lost_without_streaming_and_kept_with_it(self):
        r = self.ask("slow", stream=False)
        self.assertEqual((r["ok"], r["status"]), (False, 0))
        self.assertIn("RemoteDisconnected", r["error"])
        r = self.ask("slow")
        self.assertEqual((r["ok"], r["status"], r["text"], r["finish"], r["error"]), (True, 200, "caf\u00e9 ok", "stop", None))
        self.assertGreater(r["latency_s"], self.CUT)
        self.assertEqual(self.ask("long")["finish"], "length")   # propose.py records an answer cut by its own limit as such

    def test_a_stream_that_stops_early_is_a_failed_call_not_a_short_answer(self):
        r = self.ask("cut")
        self.assertEqual((r["ok"], r["status"], r["text"]), (False, 0, None))
        self.assertIn("without a finish_reason after 7 characters", r["error"])
        r = self.ask("stream error")
        self.assertEqual((r["ok"], r["text"]), (False, None))
        self.assertIn("worker lost", r["error"])

    def test_other_answers_pass_through(self):
        r = self.ask("refused")
        self.assertEqual((r["ok"], r["status"]), (False, 400))
        self.assertIn("DEGRADED", r["error"])
        r = self.ask("plain")
        self.assertEqual((r["ok"], r["text"], r["usage"]), (True, "whole", {"total_tokens": 7}))

    def test_the_whole_stream_has_a_time_limit(self):
        r = self.ask("slow", timeout=self.CUT / 2)   # each silence is shorter than this; the answer is not
        self.assertEqual((r["ok"], r["status"]), (False, 0))
        self.assertIn("TimeoutError", r["error"])

    def test_a_cut_stream_says_whether_text_was_coming(self):
        for kind in ("slow", "slow, other name"):
            r = self.ask(kind, timeout=self.CUT)
            self.assertEqual((r["ok"], r["status"], r["text"]), (False, 0, None))   # still a failed call
            self.assertRegex(r["error"], r"still open after 0\.6 s: 0 characters of answer and [2468] of reasoning came, the first after 0 s$")
        r = self.ask("queued", timeout=self.CUT)
        self.assertEqual((r["ok"], r["status"]), (False, 0))
        self.assertRegex(r["error"], r"still open after 0\.6 s: no text came in [1-5] lines$")
        self.assertEqual([self.ask("odd reasoning")[k] for k in ("ok", "text", "error")], [True, "ok", None])


class ClaimControlProbe(unittest.TestCase):
    """K163/K174: router/review/claim-control/probe.py replays decide_claims with two controls per run (Q85)."""
    def test_one_failed_control_names_its_run(self):
        import importlib.util, io, contextlib, tempfile
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review", "claim-control")
        spec = importlib.util.spec_from_file_location("claim_probe", os.path.join(d, "probe.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        runs = sorted(m.requests(os.path.join(d, "claims.json"), os.path.join(d, "sample.json")))
        self.assertEqual(sum(len(v) for v in m.requests(os.path.join(d, "claims.json"), os.path.join(d, "sample.json")).values()), 90)
        def fake(q, kept, calls):   # the real signature; drops the keep control on the first run only
            n = len(kept) - 2
            return {"keep": [n] if q != first_q else [], "p_keep": [0.9] * len(kept)}
        first_q = m.requests(os.path.join(d, "claims.json"), os.path.join(d, "sample.json"))[runs[0]][0]["question"]
        real, m.research_job.decide_claims = m.research_job.decide_claims, fake
        try:
            with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(m.main(out, pause=0), 0)
                rows = [json.loads(x) for x in open(os.path.join(out, "requests.jsonl"))]
        finally:
            m.research_job.decide_claims = real
        self.assertIn("adopt: no", buf.getvalue())
        self.assertIn("failed: run %s control keep" % runs[0], buf.getvalue())
        self.assertTrue(all(r["drop_ok"] for r in rows))


class FitsContext(unittest.TestCase):
    """ITEM K180: pure pre-call check against a declared context limit."""

    def test_under_limit_returns_none(self):
        self.assertIsNone(engines.fits_context(300, 100, 1000))

    def test_over_limit_reason_names_both_numbers(self):
        reason = engines.fits_context(3000, 100, 1000)
        self.assertIn("1100", reason)
        self.assertIn("1000", reason)
        self.assertIn("context", reason.lower())

    def test_no_declared_limit_returns_none(self):
        self.assertIsNone(engines.fits_context(10 ** 9, 10 ** 9, None))

    def test_negative_inputs_raise(self):
        for args in ((-1, 0, 10), (0, -1, 10), (0, 0, -1)):
            with self.assertRaises(ValueError):
                engines.fits_context(*args)


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from router.workers import cards as worker_cards  # noqa: E402
from router.workers.test_workers import (  # noqa: E402
    TestBuildCardsAndCheckRequest,
    TestDeclaredLimitsAudit,
    TestMeasureCalls,
    TestWilsonInterval,
)
from router.test_selector import TestSelectOrder  # noqa: E402, F401
from fabric.dash.test_models import TestModelsInUse  # noqa: E402, F401


class WorkerCardPreCallGuard(unittest.TestCase):
    """P20a/K180: router/engines.py enforces router/workers/cards.DECLARED_LIMITS before network or paid_slot."""

    def test_declared_limits_enforced_before_network_and_paid_slot(self):
        import slots, urllib.request
        sent = []
        def fake_open(req, timeout=None):
            sent.append(req.full_url)
            raise AssertionError("network must not be reached when worker_guard refuses")
        lim = {
            "context_tokens": {"value": 100, "source": "test declared ctx"},
            "max_output_tokens": {"value": 50, "source": "test declared max_out"},
        }
        with mock.patch.object(urllib.request, "urlopen", fake_open), \
                mock.patch.dict(worker_cards.DECLARED_LIMITS, {
                    ("nvidia", "m-ctx"): lim,
                    ("anthropic", "claude-haiku-5-5"): lim,
                    ("openrouter_paid", "z-ai/glm-5.3-flash"): lim,
                }), \
                mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k", "OPENROUTER_API_KEY": "k",
                                             "CLAUDE_API_KEY": "k", "ROUTER_PAID_CALLS": "anthropic:1,openrouter_paid:1"}), \
                mock.patch.object(engines, "_PAID_USED", {}):
            with self.assertRaisesRegex(engines.Refused, "test declared max_out"):
                engines.compat_call("nvidia", "m-ctx", "hi", max_tokens=51)
            with self.assertRaisesRegex(engines.Refused, "test declared ctx"):
                engines.anthropic_call("claude-haiku-5-5", "x" * 300, max_tokens=10)
            with self.assertRaisesRegex(engines.Refused, "test declared max_out"):
                engines.call("openrouter", "z-ai/glm-5.3-flash", "hi", max_tokens=51, allow_paid=True)
            # Refusals happened BEFORE paid_slot was consumed
            self.assertEqual(engines._PAID_USED, {})
            # slots.run catches engines.Refused on the first filler and falls back cleanly to the second
            with mock.patch.dict(slots.SLOTS, {"drafter": [("nvidia", "m-ctx"), ("nvidia", "m-ok")]}), \
                    mock.patch.object(engines, "_post") as p_mock:
                def fake_compat(pool, model, prompt, max_tokens=0):
                    if model == "m-ctx":
                        engines.worker_guard(pool, model, len(prompt), 51)
                    return {"ok": True, "status": 200, "text": '{"ok": true}'}
                got, _, tries = slots.run("drafter", "hi", lambda p, m, pr: fake_compat(p, m, pr), lambda t: json.loads(t))
                self.assertEqual(got, {"ok": True})
                self.assertEqual([tr["ok"] for tr in tries], [False, True])
                self.assertIn("test declared max_out", tries[0]["error"])
        self.assertEqual(sent, [])


class DecisionsBatchShape(unittest.TestCase):
    """Batch mode reads p_yes through the same shape-tolerant walker as per-item mode (queue K280)."""
    def test_batch_reads_p_yes_through_walker(self):
        import decisions_probe, tempfile, urllib.request

        class FakeResp:
            status = 200
            def __init__(self, body): self.body = body
            def read(self): return self.body
            def __enter__(self): return self
            def __exit__(self, *a): return False

        answers = {"I01": {"probability": 0.9}, "I02": {"probability": 0.2}, "I03": {"unknown": 0.7}}
        body = json.dumps({"answers": answers}).encode()
        with tempfile.TemporaryDirectory() as d:
            md = os.path.join(d, "p.md")
            with open(md, "w") as f:
                f.write("### I01\nchange one\n### I02\nchange two\n### I03\nchange three\n")
            out = os.path.join(d, "out.json")
            with mock.patch.object(urllib.request, "urlopen", lambda req, timeout=None: FakeResp(body)), \
                    mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
                decisions_probe.main("m", md, out, "batch")
            with open(out) as f:
                res = {r["id"]: r for r in json.load(f)["results"]}
        self.assertEqual(res["I01"]["p_yes"], 0.9)
        self.assertEqual(res["I02"]["p_yes"], 0.2)
        for iid in ("I01", "I02"):
            self.assertIsNotNone(res[iid]["p_yes"])
            self.assertEqual(res[iid]["status"], 200)
        # no recognised probability key: p_yes None, parse failure visible in raw
        self.assertIsNone(res["I03"]["p_yes"])
        self.assertIsNone(res["I03"]["verdict"])
        self.assertIn("unknown", res["I03"]["raw"])


class SlotsPaidReservation(unittest.TestCase):
    """2026-12-16: Haiku joins the coder chain, used only when the run reserved Anthropic calls and has the key."""
    HAIKU = ("anthropic", "claude-haiku-5-5")

    def test_haiku_dropped_without_reservation_or_key(self):
        import slots
        for env in ({"PAID_FALLBACK": "0", "ROUTER_PAID_CALLS": "", "CLAUDE_API_KEY": "k"},
                    {"PAID_FALLBACK": "0", "ROUTER_PAID_CALLS": "anthropic:3", "CLAUDE_API_KEY": ""},
                    {"PAID_FALLBACK": "1", "ROUTER_PAID_CALLS": "openrouter_paid:3", "CLAUDE_API_KEY": "k"}):
            with mock.patch.dict(os.environ, env):
                self.assertNotIn(self.HAIKU, slots.chain("coder"), env)

    def test_haiku_first_when_reserved_and_openrouter_paid_still_gated(self):
        import slots
        with mock.patch.dict(os.environ, {"PAID_FALLBACK": "0", "ROUTER_PAID_CALLS": "anthropic:3", "CLAUDE_API_KEY": "k"}):
            c = slots.chain("coder")
            self.assertEqual(c[0], self.HAIKU)
            self.assertFalse(any(p == "openrouter_paid" for p, _ in c))   # no OpenRouter reservation, no paid OpenRouter

    def test_anthropic_filler_routes_to_anthropic_call(self):
        import slots
        eng = mock.Mock()
        eng.anthropic_call.return_value = {"ok": True, "text": "x"}
        slots.call(eng, "anthropic", "claude-haiku-5-5", "p")
        eng.anthropic_call.assert_called_once_with("claude-haiku-5-5", "p", max_tokens=12000)


class SlotsNimArgs(unittest.TestCase):
    """2026-12-26: the coder asked NIM GLM-5.3 Flash plainly at full effort and got a usable reply on 2 of 18 calls (504 at
    302 s, or all 16,000 tokens spent reasoning); the proposer asks it streamed at low effort and got 217 of 232."""

    def test_glm_on_nim_is_streamed_at_low_effort(self):
        import slots
        eng = mock.Mock()
        slots.call(eng, "nvidia", "z-ai/glm-5.3-flash", "p")
        eng.compat_call.assert_called_once_with("nvidia", "z-ai/glm-5.3-flash", "p", max_tokens=16000, stream=True, effort="low")

    def test_other_nim_models_keep_the_plain_call(self):
        import slots
        eng = mock.Mock()
        slots.call(eng, "nvidia", "nvidia/nemotron-3-ultra-550b-a55b", "p")
        eng.compat_call.assert_called_once_with("nvidia", "nvidia/nemotron-3-ultra-550b-a55b", "p", max_tokens=16000)

    def test_the_settings_reach_the_request(self):
        """Through the real compat_call: the body asks for a stream and NIM's reasoning_effort field."""
        import slots
        sent = {}

        def fake(req):
            sent["body"] = json.loads(req.data)
            return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}, {}
        def offline(req):
            raise AssertionError("a plain request was sent")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}), mock.patch.object(engines, "_stream_h", fake), \
                mock.patch.object(engines, "_send_h", offline):
            r = slots.call(engines, "nvidia", "z-ai/glm-5.3-flash", "p")
        self.assertTrue(r["ok"])
        self.assertTrue(sent["body"]["stream"])
        self.assertEqual(sent["body"]["reasoning_effort"], "low")


class SlotsCircuitBreaker(unittest.TestCase):
    """Outcomes copied from worker run 49759999124's router_outcomes.json (2026-12-16): both paid OpenRouter fillers
    had only API failures (403, credit spent) yet were tried before Haiku."""
    OUT = {"coder": {
        "anthropic:claude-haiku-5-5": {"api_passes": 0.83, "api_fails": 1.0, "passes": 0.0, "fails": 0.93, "usd_per_call": 0.01},
        "nvidia:nvidia/nemotron-3-ultra-550b-a55b": {"api_passes": 7.34, "api_fails": 0.96, "passes": 0.0, "fails": 8.18},
        "openrouter_paid:deepseek/deepseek-v4.1-flash-1017": {"api_passes": 0.0, "api_fails": 6.11, "passes": 0.0, "fails": 0.1},
        "openrouter_paid:z-ai/glm-5.3-flash": {"api_passes": 0.0, "api_fails": 2.12, "passes": 0.0, "fails": 0.0}}}
    ENV = {"PAID_FALLBACK": "1", "ROUTER_PAID_CALLS": "openrouter_paid:3,anthropic:3", "CLAUDE_API_KEY": "k"}

    def test_dead_pools_go_last_unless_probed(self):
        import random
        import slots
        with mock.patch.dict(os.environ, self.ENV):
            probes = 0
            for seed in range(200):
                c = slots.chain("coder", outcomes=self.OUT, rng=random.Random(seed))
                live = [f for f in c if f[0] != "openrouter_paid"]
                self.assertEqual(len(c), 5)   # NIM GLM-5.3 Flash joined the coder chain (2026-12-26)
                if c[:len(live)] != live:   # a dead pool ahead of a live one: only on a probe
                    probes += 1
            self.assertLess(probes, 60)   # each of 2 dead pools is probed about 1 time in 10

    def test_live_pool_with_failures_is_not_tripped(self):
        import random
        import slots
        rec = {"coder": {"nvidia:nvidia/nemotron-3-ultra-550b-a55b": {"api_passes": 1.0, "api_fails": 9.0}}}
        self.assertFalse(slots._tripped("coder", ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"), rec, random.Random(0)))


class SlotsSelectorIntegration(unittest.TestCase):
    def test_bad_shaped_outcomes_fall_back_to_static_order(self):
        """Valid JSON of the wrong shape (PR #544 review) falls back to the static fillers instead of crashing a draft."""
        import random
        import slots
        with mock.patch.dict(os.environ, {"PAID_FALLBACK": "0"}, clear=False):
            static = slots.chain("coder")
            for bad in ({"coder": None}, {"coder": {"nvidia:nvidia/nemotron-3-ultra-550b-a55b": {"passes": "x"}}},
                        {"coder": {"nvidia:nvidia/nemotron-3-ultra-550b-a55b": None}}):
                self.assertEqual(slots.chain("coder", outcomes=bad, rng=random.Random(0)), static, bad)

    def test_chain_and_run_use_outcomes_and_env_file_with_online_update(self):
        import random, tempfile
        import slots
        outcomes = {
            "reader": {
                "cloudflare:@cf/openai/gpt-oss-120b": {"passes": 1, "fails": 12, "latency_s": 120.0},
                "nvidia:nvidia/nemotron-3-ultra-550b-a55b": {"passes": 18, "fails": 0, "latency_s": 8.0},
            }
        }
        with mock.patch.dict(os.environ, {"PAID_FALLBACK": "0"}, clear=False):
            ordered = slots.chain("reader", outcomes=outcomes, rng=random.Random(0), weights={"quota": 1.0, "usd": 1.0, "latency": 0.005, "tokens": 0.0, "compute": 0.0})
            self.assertEqual(ordered[0], ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"))
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                json.dump(outcomes, tf)
                tf_path = tf.name
            try:
                with mock.patch.dict(os.environ, {"ROUTER_OUTCOMES_JSON": tf_path}):
                    via_env = slots.chain("reader", rng=random.Random(0))
                    self.assertEqual(via_env[0], ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"))
            finally:
                os.unlink(tf_path)

        live_out = {
            "coder": {
                "nvidia:nvidia/nemotron-3-ultra-550b-a55b": {"passes": 6, "fails": 0, "latency_s": 20.0},
                "openrouter_paid:deepseek/deepseek-v4.1-flash-1017": {"passes": 6, "fails": 0, "usd_per_call": 0.005},
                "openrouter_paid:z-ai/glm-5.3-flash": {"passes": 6, "fails": 0, "usd_per_call": 0.002},
            }
        }
        calls = []
        def fake_ask(pool, model, prompt):
            calls.append((pool, model))
            if pool == "nvidia":
                return {"ok": False, "status": 0, "latency_s": 340.0, "text": None, "error": "timeout"}
            return {"ok": True, "status": 200, "latency_s": 2.0, "usage": {"cost": 0.002, "total_tokens": 500}, "text": '{"ok": 1}'}
        with mock.patch.dict(os.environ, {"PAID_FALLBACK": "1"}):
            got, _, tries = slots.run("coder", "p", fake_ask, lambda t: json.loads(t), outcomes=live_out, rng=random.Random(1), decay=0.80)
        self.assertEqual(got, {"ok": 1})
        self.assertEqual(tries[0]["pool"], "nvidia")
        self.assertEqual(tries[0]["ok"], False)
        self.assertEqual(tries[0]["slot"], "coder")
        self.assertEqual(tries[0]["parse_ok"], False)
        self.assertGreater(live_out["coder"]["nvidia:nvidia/nemotron-3-ultra-550b-a55b"]["fails"], 0.9)
        self.assertGreater(live_out["coder"]["nvidia:nvidia/nemotron-3-ultra-550b-a55b"]["latency_s"], 50.0)

    def test_run_persists_env_outcomes_and_stamps_slot_parse_ok(self):
        import random, tempfile
        import slots
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "outcomes.json")
            with mock.patch.dict(os.environ, {"ROUTER_OUTCOMES_JSON": p, "PAID_FALLBACK": "0"}):
                got, last, tries = slots.run(
                    "reader",
                    "prompt",
                    lambda pool, model, pr: {"ok": True, "status": 200, "latency_s": 4.0, "text": '{"claims": []}'},
                    lambda t: json.loads(t),
                    rng=random.Random(0),
                )
            self.assertEqual(got, {"claims": []})
            self.assertEqual(last["slot"], "reader")
            self.assertIs(last["parse_ok"], True)
            self.assertEqual(tries[0]["slot"], "reader")
            saved = json.load(open(p, encoding="utf-8"))
            self.assertIn("reader", saved)
            first_key = next(iter(saved["reader"]))
            self.assertGreater(saved["reader"][first_key]["passes"], 0.9)

            # Factorized outcomes update api_passes/api_fails while leaving verified passes/fails untouched
            init_f = {
                "reader": {
                    "cloudflare:@cf/openai/gpt-oss-120b": {
                        "passes": 10.0, "fails": 0.0, "api_passes": 2.0, "api_fails": 0.0, "latency_s": 5.0,
                    },
                    "nvidia:nvidia/nemotron-3-ultra-550b-a55b": {
                        "passes": 0.0, "fails": 8.0, "api_passes": 1.0, "api_fails": 8.0, "latency_s": 50.0,
                    },
                }
            }
            json.dump(init_f, open(p, "w", encoding="utf-8"))
            with mock.patch.dict(os.environ, {"ROUTER_OUTCOMES_JSON": p, "PAID_FALLBACK": "0"}):
                _, _, f_tries = slots.run(
                    "reader",
                    "prompt",
                    lambda pool, model, pr: {"ok": True, "status": 200, "latency_s": 4.0, "text": '{"claims": []}'},
                    lambda t: json.loads(t),
                    rng=random.Random(0),
                )
            ran_key = f"{f_tries[0]['pool']}:{f_tries[0]['model']}"
            saved_f = json.load(open(p, encoding="utf-8"))["reader"][ran_key]
            self.assertEqual(saved_f["passes"], init_f["reader"][ran_key]["passes"])
            self.assertGreater(saved_f["api_passes"], init_f["reader"][ran_key]["api_passes"])


class ReviewPromptPaths(unittest.TestCase):
    """K287: review.py reads only regular, non-symlink files under router/review/. The engine spec is nonexistent, so this runs offline."""
    HERE = os.path.dirname(os.path.abspath(__file__))
    REVIEW = os.path.join(HERE, "review")

    def run_review(self, prompt, out):
        return subprocess.run([sys.executable, os.path.join(self.HERE, "review.py"), prompt, out, "nosuch:model"],
                              capture_output=True, text=True, timeout=120)

    def test_refused_paths_exit_nonzero_and_create_nothing(self):
        os.makedirs(self.REVIEW, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            outside = os.path.join(tmp, "prompt.md")
            with open(outside, "w") as f:
                f.write("outside")
            link = os.path.join(self.REVIEW, "k287-link.md")
            os.symlink(outside, link)
            cases = {"traversal": os.path.join(self.REVIEW, "..", "test_router.py"),
                     "absolute": outside, "symlink": link}
            try:
                for name, p in cases.items():
                    with self.subTest(case=name):
                        out = os.path.join(tmp, "out-" + name)
                        r = self.run_review(p, out)
                        self.assertNotEqual(r.returncode, 0)
                        self.assertIn("refused", r.stderr)
                        self.assertFalse(os.path.exists(out))
            finally:
                os.unlink(link)

    def test_regular_file_under_review_is_accepted(self):
        os.makedirs(self.REVIEW, exist_ok=True)
        fd, p = tempfile.mkstemp(dir=self.REVIEW, suffix=".md")
        with os.fdopen(fd, "w") as f:
            f.write("prompt")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "out")
                r = self.run_review(p, out)
                self.assertNotIn("refused", r.stderr)
                self.assertTrue(os.path.isdir(out))   # reached the engine step
        finally:
            os.unlink(p)


class CodeReviewerChain(unittest.TestCase):
    def test_s108_code_reviewer_chain_leads(self):
        import slots
        with mock.patch.dict(os.environ, {"PAID_FALLBACK": "0"}):
            os.environ.pop("ROUTER_OUTCOMES_JSON", None)   # no recorded outcomes: static order
            c = slots.chain("code_reviewer")
        # gpt-oss leads since 2026-12-27: NIM step-5 and kimi answered 0 of 13 calls (all 504 at ~302 s)
        self.assertEqual(c[0], ("groq", "openai/gpt-oss-120b"))
        self.assertEqual(c[1], ("cloudflare", "@cf/openai/gpt-oss-120b"))
        for f in (("nvidia", "stepfun-ai/step-5-preview"), ("nvidia", "moonshotai/kimi-k3.1-pro")):
            self.assertIn(f, c[2:])


class DesignVariance(unittest.TestCase):
    """K460: design_variance.py imports without running its script body; row() builds one result's dict."""
    def test_import_and_row(self):
        import importlib
        with mock.patch.object(sys, "argv", ["design_variance.py", "/nonexistent/runs"]):
            dv = importlib.import_module("router.analysis.design_variance")
        # tokens as a dict: the code reads tokens.get(...), so a bare int would fail in the existing token expression
        r = dv.row({"task": "t", "arm": "a", "passed": True, "calls": 3, "tokens": {"total": 100}}, "b")
        self.assertIsInstance(r, dict)
        self.assertEqual(r["calls"], 3.0)

    def test_zero_calls_is_kept(self):
        import importlib
        with mock.patch.object(sys, "argv", ["design_variance.py", "/nonexistent/runs"]):
            dv = importlib.import_module("router.analysis.design_variance")
        d = {"task": "t", "arm": "a", "passed": True, "calls": 0, "tokens": {"total": 100}}
        self.assertEqual(dv.row(d, "b")["calls"], 0.0)
        d_none = dict(d, calls=0, llm_calls=None)
        self.assertEqual(dv.row(d_none, "b")["calls"], 0.0)
        d_nokey = {"task": "t", "arm": "a", "passed": True, "tokens": {"total": 100}}
        self.assertIsNone(dv.row(d_nokey, "b")["calls"])


if __name__ == "__main__":
    unittest.main()
