"""One free, read-only call per repository key; records only the HTTP status and rate-limit headers (queue Q84,
Claude chat 2026-11-24). Never prints the key or the response body; the body is untrusted and is not parsed.

python3 -I router/keys_probe.py NAME   (reads the key from the environment variable of the same name)
Exit 0 always: a probe failing is data, recorded in its line, not a CI failure. Endpoints and their sources:
"""
import base64, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request

# name -> (url, how the key is sent, source). Each is a documented list/whoami call that costs nothing.
PROBES = {
    "SCALEWAY_SECRET_KEY": ("https://api.scaleway.ai/v1/models", "bearer",   # the secret key, not SCALEWAY_ACCESS_ID (owner 2026-12-09)
                         "scaleway.com/en/docs/generative-apis/api-cli/using-models-api"),
    "ARTIFICIALANALYSIS_API_KEY": ("https://artificialanalysis.ai/api/v2/language/models/free", "x-api-key",
                                   "artificialanalysis.ai/api/v2/openapi (free tier: 10 requests a day)"),
    "DEEPINFRA_API_KEY": ("https://api.deepinfra.com/v1/openai/models", "bearer", "unverified: OpenAI-compatible models list"),
    "FIREWORKS_API_KEY": ("https://api.fireworks.ai/inference/v1/models", "bearer", "unverified: OpenAI-compatible models list"),
    "HUGGINGFACE_API_KEY": ("https://huggingface.co/api/whoami-v2", "bearer", "unverified: Hub whoami"),
    "OPENALEX_API_KEY": ("https://api.openalex.org/works?per-page=1&search=probe&api_key={k}", "query", "unverified: api_key parameter"),
    "CORE_API_KEY": ("https://api.core.ac.uk/v3/search/works/?q=probe&limit=1", "bearer", "CORE API v3: the path needs its trailing slash (without it: 301 to the slash form, measured 2026-11-24)"),
    "OPENML_API_KEY": ("https://www.openml.org/api/v1/json/data/list/limit/1?api_key={k}", "query", "unverified: OpenML REST v1"),
    "E2B_API_KEY": ("https://api.e2b.dev/sandboxes", "x-api-key-e2b", "unverified: list running sandboxes (creates none)"),
    "VAST_API_KEY": ("https://console.vast.ai/api/v0/users/current/", "bearer", "unverified: current user"),
    "VULTR_API_KEY": ("https://api.vultr.com/v2/account", "bearer", "unverified: account info"),
    "BENCHLM_API_KEY": ("https://data.benchlm.ai/v1/usage", "bearer",
                        "benchlm.ai/data/access: usage checks do not use a read; free 1,000 reads a month, 30 a minute"),
    "OPENCODE_API_KEY": ("https://opencode.ai/inference/v1/models", "bearer",
                         "opencode.ai/docs (Console): the list is public; measured 2026-11-25: no key 200, a bad key 401, so 200 means the key is valid"),
    "UPSTASH_API_KEY": ("https://api.upstash.com/v2/redis/databases", "basic-upstash",
                        "upstash.com/docs/devops/developer-api/authentication: HTTP Basic EMAIL:API_KEY; list only"),
    "KAGGLE_API_KEY": ("https://www.kaggle.com/api/v1/datasets/list?page=1", "kaggle",
                       "unverified: Kaggle public API v1; a legacy 32-hex key goes as HTTP Basic USERNAME:KEY, a new "
                       "access token (kaggle.com/settings/api) as Bearer, as kagglesdk's BearerAuth sends it. The list "
                       "is served logged out (K190, run 47499507138), so only the wrong-key control proves the key"),
}
BASIC_USER = {"basic-upstash": "UPSTASH_EMAIL", "basic-kaggle": "KAGGLE_USERNAME"}   # the user half of HTTP Basic
LEGACY_KAGGLE = re.compile(r"[0-9a-f]{32}")   # the old kaggle.json key shape; anything else is an access token
NOT_PROBED = {}
WRONG_KEY = "exagium-wrong-key"
KEEP = ("ratelimit", "rate-limit", "remaining", "retry-after", "x-ratelimit")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would resend the key header (or a key in the query) to wherever the server points (review
    2026-11-24, reproduced): refuse it, so a 3xx is recorded as a status."""
    def redirect_request(self, *a, **k):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def clean(v, key):
    """A header value as recorded: never one that contains the key in any form, at most 64 characters, no newlines or
    table pipes (the summary is a Markdown table)."""
    v = str(v)
    if key and (key in v or urllib.parse.quote(key, safe="") in v):
        return "[dropped: contains the key]"
    return v.replace("\n", " ").replace("\r", " ").replace("|", "/")[:64]


def probe(name, key):
    url, how, src = PROBES[name]
    if how == "kaggle":
        how = "basic-kaggle" if LEGACY_KAGGLE.fullmatch(key) else "bearer"
    headers = {"User-Agent": "exagium-keys-probe"}
    if how == "bearer":
        headers["Authorization"] = "Bearer " + key
    elif how == "x-api-key":
        headers["x-api-key"] = key
    elif how == "x-api-key-e2b":
        headers["X-API-Key"] = key
    elif how in BASIC_USER:
        user = os.environ.get(BASIC_USER[how], "")
        if not user:
            return {"key": name, "url": url.split("?")[0], "status": None, "skipped": f"{BASIC_USER[how]} not set", "source": src}
        headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()
    else:
        url = url.format(k=urllib.parse.quote(key, safe=""))
    shown = url.split("?")[0]
    if not url.startswith("https://"):
        return {"key": name, "url": shown, "status": None, "error": "not https", "source": src}
    t0 = time.time()
    try:
        with OPENER.open(urllib.request.Request(url, headers=headers), timeout=20) as r:
            status, h = r.status, r.headers
    except urllib.error.HTTPError as e:
        status, h = e.code, e.headers
    except Exception as e:   # network, TLS, DNS: recorded, not raised
        return {"key": name, "url": shown, "status": None, "error": type(e).__name__, "source": src}
    control_status = None
    if status == 200:
        wrong_url, wrong_headers = url, dict(headers)
        if how == "bearer":
            wrong_headers["Authorization"] = "Bearer " + WRONG_KEY
        elif how == "x-api-key":
            wrong_headers["x-api-key"] = WRONG_KEY
        elif how == "x-api-key-e2b":
            wrong_headers["X-API-Key"] = WRONG_KEY
        elif how in BASIC_USER:
            user = os.environ.get(BASIC_USER[how], "")
            wrong_headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:{WRONG_KEY}".encode()).decode()
        else:
            wrong_url = url.replace(urllib.parse.quote(key, safe=""), urllib.parse.quote(WRONG_KEY, safe=""))
        try:
            with OPENER.open(urllib.request.Request(wrong_url, headers=wrong_headers), timeout=20) as r:
                control_status = r.status
        except urllib.error.HTTPError as e:
            control_status = e.code
        except Exception:   # network, TLS, DNS: recorded, not raised
            control_status = None
    limits = {k.lower(): clean(v, key) for k, v in (h or {}).items() if any(s in k.lower() for s in KEEP)}
    out = {"key": name, "url": shown, "status": status, "ok": False, "limits": limits,
           "latency_s": round(time.time() - t0, 2), "source": src, "key_proven": False, "auth": how}
    if status == 200:
        out["control_status"] = control_status
        out["key_proven"] = control_status in (401, 403)
        # K190: a 200 proves nothing when a wrong key also gets one (an endpoint served logged out). ok means proven.
        out["ok"] = out["key_proven"]
        if not out["key_proven"]:   # review of PR #447: only a 2xx control means the endpoint ignores the key
            out["unproven"] = (f"a wrong key got {control_status}: this endpoint does not check the key"
                               if control_status and 200 <= control_status < 300 else
                               f"the wrong-key control got {control_status}, not 401/403: the key is not proven")
    return out


def main(name):
    if name in NOT_PROBED:
        out = {"key": name, "status": None, "skipped": NOT_PROBED[name]}
    elif name not in PROBES:
        out = {"key": name, "status": None, "skipped": "no probe defined"}
    elif not os.environ.get(name):
        out = {"key": name, "status": None, "skipped": "secret not set"}
    else:
        out = probe(name, os.environ[name])
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
