"""Free inference engines behind one call. Standard library only.

Keys come from the environment (GitHub secrets) and are never printed or logged.
Every call returns a record: engine, model, ok, status, latency_s, usage, text, error.
"""
import json, os, re, time, urllib.request, urllib.error


def schema_response_format(name, schema):
    """OpenAI-compatible JSON-schema response_format; validates before building it."""
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError("name must be a non-empty [a-z0-9_] string")
    if not isinstance(schema, dict):
        raise ValueError("schema must be a dict")
    return {"type": "json_schema",
            "json_schema": {"name": name, "schema": schema, "strict": True}}


def fits_context(prompt_chars, max_tokens, context_tokens):
    """Pure pre-call check: None when the estimated token use fits a declared context limit, else a reason."""
    if prompt_chars < 0 or max_tokens < 0 or (context_tokens is not None and context_tokens < 0):
        raise ValueError("prompt_chars, max_tokens and context_tokens must be non-negative")
    if context_tokens is None:
        return None
    estimated = (prompt_chars + 2) // 3 + max_tokens
    if estimated > context_tokens:
        return f"estimated {estimated} tokens (prompt {prompt_chars} chars / 3 + max_tokens {max_tokens}) exceeds context limit {context_tokens}"
    return None


TIMEOUT = 180
# Groq sits behind Cloudflare, which refuses Python's default "Python-urllib/3.x" User-Agent with 403 "error
# code: 1010" before any key is checked (reproduced 2026-11-18: same URL, named agent -> 401 without a key).
UA = "exagium-router/1.0 (+https://github.com/5kasgard/exagium)"


def _ua(req):
    if not req.has_header("User-agent"):
        req.add_header("User-Agent", UA)
    return req


def _post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    return _send(req)


def _get(url, headers):
    return _send(urllib.request.Request(url, headers=headers))


def _obj(j):
    """A reply body that parsed but is not a JSON object (a list, null, a number) becomes an error record: every caller
    reads it with .get, and before 2026-12-30 a 200 with a list or null body raised AttributeError in the caller instead of
    returning a failed call (backtest of 2026-12-29, blind tests g000, g005, g008, g036, g048; still so on 9cab27b)."""
    return j if isinstance(j, dict) else {"_error": f"reply body is a JSON {type(j).__name__}, not an object"}


def _first_choice(j):
    """The first choice's message and finish_reason of an OpenAI-style reply, ({}, None) when the shape is wrong. Pure."""
    c = j.get("choices")
    c0 = c[0] if isinstance(c, list) and c and isinstance(c[0], dict) else {}
    m = c0.get("message")
    return (m if isinstance(m, dict) else {}), c0.get("finish_reason")


def _send(req):
    try:
        with urllib.request.urlopen(_ua(req), timeout=TIMEOUT) as r:
            return r.status, _obj(json.loads(r.read().decode()))
    except urllib.error.HTTPError as e:
        return e.code, {"_error": _scrub(e.read().decode(errors="replace"))[:600]}   # scrub, then cut (GLM F043)
    except Exception as e:  # network, timeout, bad JSON
        return 0, {"_error": _scrub(f"{type(e).__name__}: {e}")[:600]}


# OpenAI-compatible free pools (added 2026-11-14). name: (base URL or env var holding it, key env var).
# Listed is not the same as usable: the probe measures each before anything is routed to it.
OPENAI_COMPAT = {
    "llm7": ("https://api.llm7.io/v1", "LLM7_API_KEY"),
    "nara": ("env:NARA_BASE_URL", "NARA_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "sambanova": ("https://api.sambanova.ai/v1", "SAMBANOVA_API_KEY"),
    "cohere": ("https://api.cohere.ai/compatibility/v1", "COHERE_API_KEY"),
    "inferbase": ("https://api.inferbase.ai/v1", "INFERBASE_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),   # added 2026-11-18: owner's xAI key, paid credit
    "crowllm": ("env:CROWLLM_BASE_URL", "CROWLLM_API_KEY"),
}
# OpenRouter takes the same requests. It is kept out of the list, because the probe asks any model of every pool in the list, and this
# account holds credit: compat_call sends only its free models (":free"); call() has the paid path, which the ledger caps.
OPENROUTER = ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")
# Also scrubbed: values that are not keys but are secrets in Actions and could appear in error text that is
# committed to the public router-runs branch (account ID in Cloudflare URLs, private base URLs; audit Q52).
SECRET_ENVS = ("CLAUDE_API_KEY", "OPENROUTER_API_KEY", "CLOUDFLARE_API_TOKEN", "GEMINI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "NARA_BASE_URL",
               "CROWLLM_BASE_URL") + tuple(v[1] for v in OPENAI_COMPAT.values())


# Queue P4: spend caps at the call site. These pools hold the owner's money (Cerebras $10, xAI $5, Gemini credit), so a
# call to one is refused before any network traffic unless (1) the workflow lists the pool in ROUTER_PAID_POOLS, (2) the
# call fits the per-call caps, and (3) ROUTER_USAGE_LOG names a log file and today's (UTC) calls to that pool in it are
# under the daily cap. Worst case per pool per day is calls_per_day x (prompt_chars/4 + max_tokens) tokens; prices change,
# so the caps are in calls and tokens and the log keeps each call's reported usage for the real figure.
PAID = {"cerebras": dict(max_tokens=2000, prompt_chars=40000, calls_per_day=50),
        "xai": dict(max_tokens=2000, prompt_chars=40000, calls_per_day=30),
        "gemini": dict(max_tokens=2000, prompt_chars=40000, calls_per_day=50)}


# Declared max input chars per paid engine, only where a source records the provider's limit. Empty until sourced.
PAID_INPUT_LIMITS = {}


class Refused(ValueError):
    """A paid call the caps don't allow; raised before any request is sent."""


def _today_calls(log, engine):
    day, n = time.strftime("%Y-%m-%d", time.gmtime()), 0
    try:
        with open(log) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                n += r.get("engine") == engine and str(r.get("t", "")).startswith(day)
    except FileNotFoundError:
        pass
    return n


def paid_guard(engine, prompt_chars, max_tokens):
    cap = PAID.get(engine)
    if cap is None:
        return
    limit = PAID_INPUT_LIMITS.get(engine)
    if limit is not None and prompt_chars > limit:
        raise Refused(f"{engine}: prompt is {prompt_chars} chars, over its declared input limit of {limit}")
    allowed = {x.strip() for x in os.environ.get("ROUTER_PAID_POOLS", "").split(",") if x.strip()}
    if engine not in allowed:
        raise Refused(f"{engine} is a paid pool; this workflow does not list it in ROUTER_PAID_POOLS")
    if max_tokens > cap["max_tokens"] or prompt_chars > cap["prompt_chars"]:
        raise Refused(f"{engine}: call over the per-call cap ({max_tokens} > {cap['max_tokens']} tokens or "
                      f"{prompt_chars} > {cap['prompt_chars']} prompt chars)")
    log = os.environ.get("ROUTER_USAGE_LOG")
    if not log:
        raise Refused(f"{engine}: no ROUTER_USAGE_LOG, so the daily cap can't be enforced")
    if _today_calls(log, engine) >= cap["calls_per_day"]:
        raise Refused(f"{engine}: daily cap of {cap['calls_per_day']} calls reached (UTC day)")


_WORKER_CARDS = None


def _worker_cards():
    """Load router/workers/cards.py on first use without circular import issues."""
    global _WORKER_CARDS
    if _WORKER_CARDS is None:
        import importlib.util, sys
        mod = sys.modules.get("router.workers.cards")
        if mod is None:
            repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if repo not in sys.path:
                sys.path.append(repo)
            from router.workers import cards as mod  # noqa: WPS433
        _WORKER_CARDS = mod
    return _WORKER_CARDS


def worker_guard(pool, model, prompt_chars, max_tokens):
    """Queue P20a/K180: fail fast before network or paid_slot if declared context or output limits are exceeded."""
    cards = _worker_cards()
    decl = cards.DECLARED_LIMITS.get((pool, model))
    if decl is None:
        return
    reason = cards.check_request({"declared": decl}, prompt_chars, max_tokens)
    if reason is not None:
        raise Refused(f"{pool}:{model}: {reason}")


def log_usage(rec):
    """Queue Q22: one JSON line per call (no prompt, no reply text) when ROUTER_USAGE_LOG is set."""
    log = os.environ.get("ROUTER_USAGE_LOG")
    if log:
        keep = {k: rec.get(k) for k in ("t", "engine", "model", "ok", "status", "latency_s", "usage")}
        with open(log, "a") as f:
            f.write(json.dumps(keep, sort_keys=True) + "\n")
    return rec


def compat_base(name):
    base = OPENAI_COMPAT[name][0]
    return os.environ.get(base[4:], "").rstrip("/") if base.startswith("env:") else base


def _send_h(req):
    """Like _send, but also returns the rate-limit headers (names containing 'ratelimit' or 'retry')."""
    def pick(h):
        return {k.lower(): v for k, v in (h or {}).items() if "ratelimit" in k.lower() or "retry" in k.lower()}
    try:
        with urllib.request.urlopen(_ua(req), timeout=TIMEOUT) as r:
            return r.status, _obj(json.loads(r.read().decode())), pick(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, {"_error": _scrub(e.read().decode(errors="replace"))[:600]}, pick(e.headers)
    except Exception as e:
        return 0, {"_error": _scrub(f"{type(e).__name__}: {e}")[:600]}, {}


def _stream_h(req):
    """_send_h for a request with "stream": true: reads the server-sent events to the end and returns the reply in the
    shape a plain request gets, so callers need not know. Why: NVIDIA's hosted endpoint drops a request that stays
    silent for about 340 s, and a plain request is silent until the whole answer is ready. 643 of the 719 Nemotron 3
    Ultra calls that ended with status 0 since 2026-11-20 ended at 340.0-340.3 s, against 6,818 answered calls of which
    9 took longer than 340 s (worker-runs ledger/calls.jsonl, 2026-12-22); an outside measurement of the same endpoint
    found a 300 s limit on silence and a stream that ran 1,513 s (NVIDIA developer forum, thread 378789, 2026-07-31).
    A stream that stops before its finish_reason is a failed call, never a short answer. The model's schema has no
    stream_options (docs.api.nvidia.com, nemotron-3-ultra-550b-a55b), so a streamed reply may carry no usage.
    A call cut at TIMEOUT says what had come by then. From 2026-12-23 12:23Z all 14 proposer calls that got a stream were cut
    at 600 s with lines still arriving, after 165 answers at a median of 103 s, and the record could not tell a slow answer (a
    longer limit saves it) from a queue's keep-alive comments (only waiting, or another model, does)."""
    text, finish, usage, t0 = [], None, None, time.time()
    think, first, lines = 0, None, 0   # what has come so far, for the record of a call that is cut
    try:
        with urllib.request.urlopen(_ua(req), timeout=TIMEOUT) as r:
            limits = {k.lower(): v for k, v in r.headers.items() if "ratelimit" in k.lower() or "retry" in k.lower()}
            if "text/event-stream" not in (r.headers.get("Content-Type") or ""):   # the server answered in one piece
                return r.status, _obj(json.loads(r.read().decode())), limits
            for raw in r:
                if time.time() > t0 + TIMEOUT:   # the socket timeout only bounds each silence
                    came = (f"{sum(map(len, text))} characters of answer and {think} of reasoning came, the first after {first:.0f} s"
                            if first is not None else f"no text came in {lines} lines")
                    raise TimeoutError(f"stream still open after {TIMEOUT} s: {came}")
                line = raw.decode("utf-8", "replace").strip()
                lines += bool(line)
                if not line.startswith("data:"):   # blank separators, comments, event names
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                j = json.loads(data)
                if not isinstance(j, dict):
                    raise ValueError(f"a stream event is a JSON {type(j).__name__}, not an object")
                if j.get("error"):
                    return 0, {"_error": _scrub("error in the stream: " + json.dumps(j["error"]))[:600]}, limits
                usage = j.get("usage") or usage
                for c in j.get("choices") or []:
                    if not isinstance(c, dict):
                        continue
                    d = c.get("delta") if isinstance(c.get("delta"), dict) else {}
                    text.append(d.get("content") or "")
                    r1 = d.get("reasoning_content") or d.get("reasoning")   # NIM uses either name, by model
                    think += len(r1) if isinstance(r1, str) else 0   # a count for the record must never fail a good answer
                    if first is None and (text[-1] or think):
                        first = time.time() - t0
                    finish = c.get("finish_reason") or finish
        if finish is None:
            return 0, {"_error": f"the stream ended without a finish_reason after {sum(map(len, text))} characters"}, limits
        return 200, {"choices": [{"message": {"content": "".join(text) or None}, "finish_reason": finish}], "usage": usage}, limits
    except urllib.error.HTTPError as e:
        return e.code, {"_error": _scrub(e.read().decode(errors="replace"))[:600]}, {}
    except Exception as e:
        return 0, {"_error": _scrub(f"{type(e).__name__}: {e}")[:600]}, {}


def compat_models(name):
    """(status, [model ids] or error text, rate-limit headers) for one OpenAI-compatible pool."""
    base, key = compat_base(name), os.environ[OPENAI_COMPAT[name][1]]
    st, j, h = _send_h(urllib.request.Request(base + "/models", headers={"Authorization": "Bearer " + key}))
    if st != 200:
        return st, _scrub(j.get("_error") or json.dumps(j))[:600], h
    return st, sorted(m.get("id", "") for m in j.get("data", []) if isinstance(m, dict)), h


def compat_call(name, model, prompt, max_tokens=64, schema=None, stream=False, effort=None):
    """stream=True asks for the reply as it is written (see _stream_h); the record returned is the same. effort: the
    reasoning_effort of a model that takes one."""
    if name == "openrouter" and not model.endswith(":free"):
        raise Refused(f"openrouter:{model} is not a free model; paid calls go through call(), which the ledger caps")
    paid_guard(name, len(prompt), max_tokens)
    worker_guard(name, model, len(prompt), max_tokens)
    t0 = time.time()
    body = {"model": model, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    if schema is not None:   # K102: (name, schema) tuple; None keeps the body exactly as it was
        body["response_format"] = schema_response_format(*schema)
    if stream:
        body["stream"] = True
    if effort is not None:   # OpenRouter's own field (openrouter.ai/docs, reasoning tokens); the others take OpenAI's
        body.update({"reasoning": {"effort": effort}} if name == "openrouter" else {"reasoning_effort": effort})
    base, key = (OPENROUTER[0], os.environ[OPENROUTER[1]]) if name == "openrouter" else (compat_base(name), os.environ[OPENAI_COMPAT[name][1]])
    req = urllib.request.Request(base + "/chat/completions", method="POST",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    st, j, h = _stream_h(req) if stream else _send_h(req)
    msg, fin = _first_choice(j)
    text = msg.get("content") if st == 200 else None
    text = text if isinstance(text, str) else None
    finish = fin if st == 200 else None   # "length" = cut off (P5, 2026-11-19)
    return log_usage({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "engine": name, "model": model,
            "ok": text is not None, "status": st, "latency_s": round(time.time() - t0, 2), "usage": j.get("usage"),
            "finish": finish,
            "text": text, "limits": h, "error": None if text is not None else _scrub(j.get("_error") or json.dumps(j))[:600]})


# Claude API on the owner's credit (CLAUDE_API_KEY, added 2026-11-20). USD per million tokens, from Anthropic's pricing
# (reported 2026-11-20): Haiku 5.5 $0.10/$0.50 for prompts up to 100,000 tokens, $0.50/$2.50 above; Sonnet 5.5 $2/$10.
# The cost is computed here from the usage the API returns and recorded as usage.cost, so the ledger's dollar cap binds.
CLAUDE_PRICES = {"claude-haiku-5-5": ((0.10, 0.50), (0.50, 2.50)), "claude-sonnet-5-5": ((2.0, 10.0), (2.0, 10.0))}


def claude_cost(model, inp, out):
    short, long_ = CLAUDE_PRICES[model]
    pi, po = short if inp <= 100_000 else long_
    return round((inp * pi + out * po) / 1e6, 6)


_PAID_USED = {}


def paid_slot(pool):
    """Take one paid request from this run's allowance, set by the workflow next to its ledger reservation as
    ROUTER_PAID_CALLS="anthropic:19,openrouter_paid:3". None set, or used up: False, and the request is not sent.
    Audit 2026-11-21 (R3 F1): the daily caps were checked only when a run reserved, on an estimate; nothing tied the
    requests a run made to what it reserved (tier reserved 5 Claude calls and made up to 15, split 2 and up to 6)."""
    caps = {}
    for x in os.environ.get("ROUTER_PAID_CALLS", "").split(","):
        k, _, v = x.strip().partition(":")
        if k and v.isdigit():
            caps[k] = int(v)
    if _PAID_USED.get(pool, 0) >= caps.get(pool, 0):
        return False
    _PAID_USED[pool] = _PAID_USED.get(pool, 0) + 1
    return True


def anthropic_call(model, prompt, max_tokens=2000, system=None):
    """One Messages API call. Only models with a known price are allowed, so every call's cost can be recorded."""
    if model not in CLAUDE_PRICES:
        raise ValueError(f"no price recorded for {model}: add it to CLAUDE_PRICES with its source first")
    worker_guard("anthropic", model, len(prompt) + len(system or ""), max_tokens)
    t0 = time.time()
    if not paid_slot("anthropic"):
        return {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "engine": "anthropic", "model": model, "ok": False,
                "status": None, "latency_s": 0, "usage": {}, "text": None, "error": "run's paid-call allowance used up or not set (ROUTER_PAID_CALLS)"}
    body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if system:
        body["system"] = system
    st, j = _post("https://api.anthropic.com/v1/messages", body,
                  {"x-api-key": os.environ["CLAUDE_API_KEY"], "anthropic-version": "2023-06-01"})
    blocks = j.get("content") if isinstance(j.get("content"), list) else []
    text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text") if st == 200 else None
    u = j.get("usage") if isinstance(j.get("usage"), dict) else {}
    inp, out = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
    usage = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out,
             "cost": claude_cost(model, inp, out)} if st == 200 else {}
    return log_usage({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "engine": "anthropic", "model": model,
                      "ok": bool(text), "status": st, "latency_s": round(time.time() - t0, 2), "usage": usage,
                      "text": text, "error": None if text else _scrub(j.get("_error") or json.dumps(j))[:600]})


def _scrub(s):
    for k in SECRET_ENVS:
        v = os.environ.get(k)
        if v and s:
            s = s.replace(v, "***")
    # provider account identifiers are not secrets but they identify the owner; logs are public (2026-11-14)
    return re.sub(r"(account|org|organization|user)(_?id)?(['\"]?\s*[:=]?\s*['\"])[^'\"]{6,}(['\"])", r"\1\2\3***\4", s, flags=re.I) if s else s


def _two_requests(a, b):
    """One usage record for two billed requests: token counts and costs summed (None when neither reported a cost)."""
    out = {"requests": 2}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
        vals = [u[k] for u in (a, b) if isinstance(u.get(k), (int, float))]
        if vals and (k != "cost" or len(vals) == 2):   # one cost missing: leave it out, so the ledger books 2 estimates
            out[k] = round(sum(vals), 6) if k == "cost" else sum(vals)
    return out


def call(engine, model, prompt, system=None, max_tokens=2000, allow_paid=False, reasoning=None):
    if engine in ("nvidia", "groq") and system is None:   # free pools the worker uses; router/pick.py spreads reviews to them (2026-11-20)
        return compat_call(engine, model, prompt, max_tokens=max_tokens)
    paid_guard(engine, len(prompt) + len(system or ""), max_tokens)
    pool_key = "openrouter_paid" if (engine == "openrouter" and not model.endswith(":free") and allow_paid) else engine
    worker_guard(pool_key, model, len(prompt) + len(system or ""), max_tokens)
    t0 = time.time()
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text, usage = None, None
    if engine == "openrouter":
        if not model.endswith(":free") and not allow_paid:   # per call only; the env switch is gone (GLM F042)
            raise ValueError(f"refusing paid OpenRouter model {model}: the account holds credit; paid calls go through "
                             f"slots.call (pool openrouter_paid), which the ledger caps")
        body = {"model": model, "messages": msgs, "max_tokens": max_tokens}
        if reasoning:   # e.g. {"effort": "low"}: paid reasoning models spent all 8,000 tokens thinking on code jobs (2026-11-20)
            body["reasoning"] = reasoning
        paid = not model.endswith(":free")
        if paid and not paid_slot("openrouter_paid"):
            return {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "engine": engine, "model": model, "ok": False,
                    "status": None, "latency_s": 0, "usage": None, "text": None,
                    "error": "run's paid-call allowance used up or not set (ROUTER_PAID_CALLS)"}
        st, j = _post("https://openrouter.ai/api/v1/chat/completions", body,
                      {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
        if st == 200 and j.get("choices"):
            text, usage = _first_choice(j)[0].get("content"), j.get("usage")
        if st == 200 and not text and j.get("provider") and paid and paid_slot("openrouter_paid"):   # the retry is a request too
            # 2026-11-21: 17 of 49 paid DeepSeek calls came back 200 with no text (one seen: provider Cohere); one retry that
            # skips the provider which returned nothing (OpenRouter provider routing), so a paid call is not wasted
            bad = j.get("provider")
            first = usage if isinstance(usage, dict) else {}
            st, j = _post("https://openrouter.ai/api/v1/chat/completions", dict(body, provider={"ignore": [bad]}),
                          {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
            usage, text = None, None   # the retry's answer or nothing: the first reply's "" must not stand as an answer (g008)
            if st == 200 and j.get("choices"):
                text, usage = _first_choice(j)[0].get("content"), j.get("usage")
            # both requests are billed: the returned record carries both, so the ledger counts 2 calls and their summed
            # cost (audit 2026-11-21, R3 F2; the record callers write to calls.jsonl keeps only usage, so it goes there)
            usage = _two_requests(first, usage if isinstance(usage, dict) else {})
            if not text:
                j = dict(j, _skipped_provider=bad)
    elif engine == "cloudflare":
        acct = os.environ["CLOUDFLARE_ACCOUNT_ID"]
        st, j = _post(f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}",
                      {"messages": msgs, "max_tokens": max_tokens},
                      {"Authorization": "Bearer " + os.environ["CLOUDFLARE_API_TOKEN"]})
        if st == 200 and j.get("success") and isinstance(j.get("result"), dict):
            r = j["result"]
            text = r.get("response") or _first_choice(r)[0].get("content")
            usage = r.get("usage")
    elif engine == "gemini":
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        st, j = _post(f"https://generativelanguage.googleapis.com/v1beta/{model}:generateContent", body,
                      {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        if st == 200 and isinstance(j.get("candidates"), list) and j["candidates"] and isinstance(j["candidates"][0], dict):
            content = j["candidates"][0].get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            parts = parts if isinstance(parts, list) else []
            text, usage = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought")), j.get("usageMetadata")
    else:
        raise ValueError(engine)
    if text is not None and not isinstance(text, str):   # a list or number from a provider is not an answer
        j, text = {"_error": f"reply text is a JSON {type(text).__name__}, not a string"}, None
    if engine == "openrouter" and not model.endswith(":free"):
        engine = "openrouter_paid"   # logged as its own pool, not the free one (GLM F039)
    return log_usage({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "engine": engine, "model": model,
            "ok": text is not None, "status": st, "latency_s": round(time.time() - t0, 2), "usage": usage,
            "text": text, "error": None if text is not None else _scrub(j.get("_error") or json.dumps(j))[:600]})


def gemini_models():
    """Text models this key may call with generateContent (name list), or an error record."""
    st, j = _get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                 {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    if st != 200:
        return st, _scrub(j.get("_error", ""))
    return st, [m["name"] for m in j.get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
