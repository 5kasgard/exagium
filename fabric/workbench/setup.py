"""Set up the owner's LobeHub workbench on Vercel + Neon (queue P36/P40, owner 2026-11-25). Standard library only.

  python3 -I fabric/workbench/setup.py project            # Vercel project (created if missing); prints nothing secret
  python3 -I fabric/workbench/setup.py neon               # Neon project + DATABASE_URL on Vercel (only if missing)
  python3 -I fabric/workbench/setup.py env NAME FROM_VAR [--build]  # upsert a Vercel env var from an env var (skipped if empty)
  python3 -I fabric/workbench/setup.py gen NAME KIND      # generate once and keep (KIND: secret32 | jwks)
  python3 -I fabric/workbench/setup.py set NAME VALUE     # a plain, non-secret value
  python3 -I fabric/workbench/setup.py domain HOST        # attach a custom domain to the project; prints its status
  python3 -I fabric/workbench/setup.py url                # the address, and whether the build is what serves it
  python3 -I fabric/workbench/setup.py search             # SEARCH_PROVIDERS / CRAWLER_IMPLS from HAS_<NAME>=true flags
  python3 -I fabric/workbench/setup.py logs [SECONDS]      # recent warnings, errors and 4xx/5xx of the live deployment,
                                                          # after a usage report: 35 days of Vercel Functions usage per
                                                          # day and project, and the deployment's recent requests by
                                                          # path, status and kind of caller (no IPs, no full user agents)

Kinds: provider keys and generated secrets are "sensitive" (runtime only: `vercel pull` cannot read them, so the
build and its third-party scripts never see them); DATABASE_URL is "encrypted" because the build runs migrations.
Reads VERCEL_API_KEY (and NEON_API_KEY for `neon`). Values are never printed: only names and what was done.
"""
import base64, datetime, http.client, json, math, os, re, secrets, signal, socket, subprocess, sys, time, urllib.error, urllib.request

PROJECT = "forge-workbench"
DOMAIN = "workbench.exagium.xyz"   # forge-workbench.vercel.app served another site (owner, 2026-11-25: 404s)
NEON_REGION = "aws-ap-southeast-2"   # Sydney, nearest to the owner
VERCEL = "https://api.vercel.com"
NEON = "https://console.neon.tech/api/v2"


CALL_TIMEOUT = 60   # seconds per socket operation; logs mode lowers it to fit its 5-minute job
TEAM = None   # Vercel Hobby accounts live in a personal team; API calls must name it (first run: 403 on create)


def call(base, path, token, method="GET", body=None):
    if base == VERCEL and TEAM:
        path += ("&" if "?" in path else "?") + "teamId=" + TEAM
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=CALL_TIMEOUT) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def vtoken():
    t = os.environ.get("VERCEL_API_KEY")
    if not t:
        sys.exit("VERCEL_API_KEY is not set")
    return t


def project_id(token):
    st, j = call(VERCEL, f"/v9/projects/{PROJECT}", token)
    if st == 200:
        return j["id"], False
    if st != 404:
        sys.exit(f"vercel project lookup: HTTP {st} {str(j.get('error', {}).get('message', ''))[:120]}")
    st, j = call(VERCEL, "/v11/projects", token, "POST", {"name": PROJECT, "framework": "nextjs"})
    if st not in (200, 201):
        sys.exit(f"vercel project create: HTTP {st} {str(j.get('error', {}).get('message', ''))[:120]}"
                 + (" (team resolved)" if TEAM else " (no team found: check the token's scope covers the account)"))
    return j["id"], True


def env_keys(token, pid):
    st, j = call(VERCEL, f"/v10/projects/{pid}/env", token)
    if st != 200:
        sys.exit(f"vercel env list: HTTP {st}")
    return {e["key"] for e in j.get("envs", []) if "production" in (e.get("target") or [])}


def put_env(token, pid, key, value, kind="sensitive"):
    if kind != "sensitive":   # an existing sensitive entry cannot change kind in place: remove it first
        st, j = call(VERCEL, f"/v10/projects/{pid}/env", token)
        for e in (j.get("envs", []) if st == 200 else []):
            if e.get("key") == key and e.get("type") != kind and "production" in (e.get("target") or []):
                call(VERCEL, f"/v9/projects/{pid}/env/{e['id']}", token, "DELETE")
    st, j = call(VERCEL, f"/v10/projects/{pid}/env?upsert=true", token, "POST",
                 {"key": key, "value": value, "type": kind, "target": ["production"]})
    if st not in (200, 201):
        sys.exit(f"vercel env {key}: HTTP {st} {str(j.get('error', {}).get('message', ''))[:120]}")


REDACT = [(re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "<email>"), (re.compile(r"[\w.-]+\.vercel\.app"), "<host>"),
          (re.compile(r"https?://\S+"), "<url>"), (re.compile(r"\b(\d{1,3}\.){3}\d{1,3}\b"), "<ip>"),
          (re.compile(r"[A-Za-z0-9_-]{32,}"), "<long>")]


def redact(text):
    """Public logs: no emails, account-named hosts, addresses, IPs or long tokens."""
    for rx, sub in REDACT:
        text = rx.sub(sub, text)
    return text


def log_row(r):
    """One line for a log record worth seeing (warning or worse, or an HTTP error), else None. Fixed fields only:
    time, level, method, route class, status. Never the message or the raw path: this repo's logs are public and
    regex redaction of free text is incomplete (GPT review of #807, 2026-12-25)."""
    if not isinstance(r, dict):
        return None
    st = r.get("responseStatusCode") if type(r.get("responseStatusCode")) is int else 0
    if r.get("level") not in ("warning", "error", "fatal") and st < 400:
        return None
    ts = ms(r.get("timestampInMs"))
    when = time.strftime("%H:%M:%S", time.gmtime(ts / 1000)) if ts is not None else "??:??:??"
    level = r.get("level") if r.get("level") in LEVELS else "?"
    return f"{when} {level} {method(r.get('requestMethod'))} {route(r.get('requestPath'))} {st}"


def ms(v):
    """A plausible epoch time in milliseconds (2001 to 2096), else None: bad data must not crash a public report."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 1e12 <= v <= 4e12 else None


LEVELS = ("debug", "trace", "info", "warning", "error", "fatal")
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")


def method(m):
    return m if m in METHODS else "?"


# Route classes: a fixed list, so nothing from a request path reaches the public log except which class it fell in.
ROUTES = [("/_next/", "next assets (/_next)"), ("/_spa/", "spa assets (/_spa)"), ("/trpc/", "api (/trpc)"),
          ("/webapi/", "api (/webapi)"), ("/api/auth/", "auth api (/api/auth)"), ("/api/", "api (/api)"),
          ("/signin", "sign-in page"), ("/signup", "sign-up page"), ("/oidc", "oidc"), ("/oauth", "oauth"),
          ("/favicon", "icons"), ("/icons/", "icons"), ("/manifest", "manifest"), ("/robots.txt", "robots.txt"),
          ("/sitemap", "sitemap"), ("/.well-known/", "well-known"), ("/share", "share pages")]
APP = ("/agent", "/group", "/settings", "/me", "/chat", "/discover", "/marketplace", "/community", "/image", "/page",
       "/task", "/goal", "/project", "/resource", "/profile", "/onboarding", "/changelog", "/labs", "/apps",
       "/channels", "/dashboard", "/eval", "/a/", "/invite/", "/music", "/video", "/acceptance", "/verify")
SCAN = re.compile(r"\.(php|asp|aspx|jsp|cgi|env|git|bak|sql|ini|ya?ml|xml|zip|tar|gz)\b|wp-|admin|phpmyadmin|"
                  r"cgi-bin|\.aws|\.ssh|config", re.I)


def route(path):
    path = (path if isinstance(path, str) else "").split("?")[0]
    if path in ("", "/"):
        return "root (/)"
    for prefix, name in ROUTES:
        if path.startswith(prefix):
            return name
    if path.startswith(APP):
        return "app pages"
    if SCAN.search(path):
        return "scanner-style path (not a LobeHub route)"
    return "other path"


FUNCTIONS = "Vercel Functions"
TO_HOURS = {"hours": 1.0, "hour": 1.0, "hrs": 1.0, "seconds": 1 / 3600, "second": 1 / 3600, "s": 1 / 3600,
            "milliseconds": 1 / 3.6e6, "ms": 1 / 3.6e6, "minutes": 1 / 60, "minute": 1 / 60}
ALLOWANCE_H = 4.0   # Hobby Active CPU included per 30 days (vercel.com/docs/pricing, Vercel Functions table, 2026-12-25)


class Deadline:
    """One wall-clock budget for the whole run, so the job ends inside workbench-logs' 5-minute timeout."""
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def left(self, reserve=0.0):
        return max(0.0, self.end - time.monotonic() - reserve)


def get_raw(path, token, dl, limit=8 << 20):
    """GET a Vercel path with the team, read at most LIMIT bytes. Returns (status, text, truncated). Never raises."""
    if TEAM:
        path += ("&" if "?" in path else "?") + "teamId=" + TEAM
    t = min(20.0, dl.left(reserve=10))
    if t < 1:
        return 0, "", False
    req = urllib.request.Request(VERCEL + path, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=t) as r:
            buf, size, chunk = [], 0, b""
            while size <= limit and dl.left(reserve=5) > 0:   # chunked, so a slow body cannot outlast the deadline
                chunk = r.read1(1 << 16)   # returns what has arrived: a slow-drip body cannot block past the deadline
                if not chunk:
                    break
                buf.append(chunk); size += len(chunk)
            body = b"".join(buf)
            cut = size > limit or (bool(chunk) and dl.left(reserve=5) <= 0)
            return r.status, body[:limit].decode("utf-8", "replace"), cut
    except urllib.error.HTTPError as e:
        return e.code, "", False
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError):
        return 0, "", False


def jsonl(text, cap=50000):
    """(rows, bad): dict rows, and how many non-empty lines were not JSON objects."""
    out, bad = [], 0
    for line in text.split("\n"):   # not splitlines(): U+2028 inside a JSON string is not a line end
        if len(out) >= cap:
            break
        if not line.strip():
            continue
        try:
            v = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(v, dict):
            out.append(v)
        else:
            bad += 1
    return out, bad


def charges(token, dl, days=35):
    """Vercel's FOCUS billing rows (JSONL) for the last DAYS days: (status, rows, truncated)."""
    now = time.time()
    frm = time.strftime("%Y-%m-%dT00:00:00.000Z", time.gmtime(now - days * 86400))
    to = time.strftime("%Y-%m-%dT00:00:00.000Z", time.gmtime(now + 86400))
    st, text, cut = get_raw(f"/v1/billing/charges?from={frm}&to={to}", token, dl)
    rows, bad = jsonl(text) if st == 200 else ([], 0)
    return st, rows, cut or bad > 0 or len(rows) >= 50000   # unreadable lines or the row cap: as partial as a cut body


DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Billing labels are printed only as these fixed names (GPT review #246: no raw provider strings in a public log).
SERVICES = {"fluid active cpu": "Fluid Active CPU", "active cpu": "Fluid Active CPU",
            "fluid provisioned memory": "Fluid Provisioned Memory", "provisioned memory": "Fluid Provisioned Memory",
            "function invocations": "Function Invocations", "function duration": "Function Duration"}
UNITS = {"hours": "hours", "hour": "hours", "hrs": "hours", "seconds": "seconds", "second": "seconds", "s": "seconds",
         "milliseconds": "ms", "ms": "ms", "minutes": "minutes", "minute": "minutes", "gb-hrs": "GB-hours",
         "gb-hours": "GB-hours", "gb-hr": "GB-hours", "requests": "requests", "invocations": "invocations",
         "count": "count"}


def service(name):
    """The fixed label for an exactly known product name, else None (the caller numbers unknown ones)."""
    return SERVICES.get(name.strip().lower())


def unit_name(u):
    return UNITS.get(u.strip().lower())


def usage_report(rows, today=None, days_back=35):
    """Lines: Active CPU in hours per day and project (units normalised; unknown units listed, never summed), the
    30-day total against the allowance, and other Functions products as counts. Other projects are numbered, not
    named. A day with no row is shown as 'no row', not as zero: the billing data omits days without usage, and a
    missing day can also be missing data."""
    names, cpu, other, unknown, svcs, units, outside = {}, {}, {}, {}, {}, {}, 0
    today = datetime.date.fromisoformat(today) if today else datetime.datetime.now(datetime.timezone.utc).date()
    first = today - datetime.timedelta(days=days_back)
    for r in rows:
        if not isinstance(r, dict) or r.get("ChargeCategory") not in (None, "Usage"):
            continue
        raw = r.get("ServiceName") if isinstance(r.get("ServiceName"), str) else ""
        if r.get("x_ServiceCategory") != FUNCTIONS:
            if "cpu" in raw.lower():   # e.g. build CPU: not this allowance, but say it was seen
                outside += 1
            continue
        # known products by exact name; any other is numbered, and one whose name mentions CPU makes the report
        # INCOMPLETE, since it may be Active CPU under a name this code does not know
        svc = service(raw) or svcs.setdefault(raw, f"other Functions product {len(svcs) + 1}")
        if svc.startswith("other") and "cpu" in raw.lower():
            unknown[(svc, "a CPU product this report does not recognise")] = \
                unknown.get((svc, "a CPU product this report does not recognise"), 0) + 1
            continue
        tags = r.get("Tags") if isinstance(r.get("Tags"), dict) else {}
        pname = tags.get("ProjectName") if isinstance(tags.get("ProjectName"), str) else ""
        label = PROJECT if pname == PROJECT else names.setdefault(pname, f"other project {len(names) + 1}")
        cps = r.get("ChargePeriodStart") if isinstance(r.get("ChargePeriodStart"), str) else ""
        try:
            day = datetime.date.fromisoformat(cps[:10]) if DAY.match(cps[:10]) else None
        except ValueError:
            day = None
        if day is None or not first <= day <= today + datetime.timedelta(days=1):
            unknown[(svc, "day missing or outside the window")] = unknown.get((svc, "day missing or outside the window"), 0) + 1
            continue
        qv = r.get("ConsumedQuantity")
        q = float(qv) if isinstance(qv, (int, float)) and not isinstance(qv, bool) and math.isfinite(qv) else None
        if q is None:
            unknown[(svc, "no usable quantity")] = unknown.get((svc, "no usable quantity"), 0) + 1
            continue
        unit = r.get("ConsumedUnit") if isinstance(r.get("ConsumedUnit"), str) else ""
        if svc == "Fluid Active CPU":
            f = TO_HOURS.get(unit.strip().lower())
            if f is None:
                unknown[(svc, "unknown unit")] = unknown.get((svc, "unknown unit"), 0) + 1
                continue
            cpu.setdefault(label, {})
            cpu[label][day] = cpu[label].get(day, 0) + q * f
        else:
            k = (svc, unit_name(unit) or units.setdefault(unit, f"unknown unit {len(units) + 1}"), label)
            other[k] = other.get(k, 0) + q
    out = []
    if not cpu and not other and not unknown:
        out.append("no Vercel Functions rows in the billing data (no usage, or the data is not available to this plan)")
    elif not cpu:
        out.append("no countable Fluid Active CPU rows (see below)")
    if cpu:
        span = sorted({d for v in cpu.values() for d in v})
        out.append(f"Fluid Active CPU, hours per day (days start 00:00 America/Los_Angeles), {span[0]} to {today}:")
        labels = [PROJECT] + sorted(l for l in cpu if l != PROJECT)
        out.append("  day         " + "  ".join(f"{l[:20]:>20s}" for l in labels))
        day = span[0]
        while day <= max(today, span[-1]):
            cells = [(f"{cpu[l][day]:20.3f}" if day in cpu.get(l, {}) else f"{'no row':>20s}") for l in labels]
            out.append(f"  {day}  " + "  ".join(cells))
            day += datetime.timedelta(days=1)
        last30 = today - datetime.timedelta(days=29)
        tot = {l: sum(v for d, v in cpu[l].items() if d >= last30) for l in labels if l in cpu}
        out.append(f"  last 30 days (from {last30}): " + ", ".join(f"{l} {h:.3f} h" for l, h in tot.items())
                   + f"; all projects {sum(tot.values()):.3f} h of {ALLOWANCE_H:g} h")
    for (svc, unit, label), q in sorted(other.items()):
        out.append(f"  {svc:26s} {label:20s} {q:14.3f} {unit}")
    if outside:
        out.append(f"  {outside} CPU rows outside Vercel Functions (e.g. builds): not this allowance, not counted")
    for (svc, why), c in sorted(unknown.items()):
        out.append(f"  not counted: {c} rows of {svc}: {why}")
    if unknown:
        out.append("  INCOMPLETE: some billing rows could not be counted, so the totals above are a lower bound")
    return out


BROWSER = re.compile(r"^Mozilla/5\.0 \((Windows|Macintosh|X11|Linux|iPhone|iPad|Android)")
CRAWLER = re.compile(r"googlebot|bingbot|applebot|duckduckbot|yandex|baiduspider|gptbot|claudebot|ccbot|"
                     r"perplexitybot|bytespider|ahrefs|semrush|petalbot|facebookexternalhit|twitterbot", re.I)
TOOL = re.compile(r"curl|wget|go-http|python-requests|aiohttp|httpx|okhttp|zgrab|masscan|censys|expanse|nuclei|"
                  r"scan|headless|scrapy|axios|libwww|java/|bot|crawl|spider", re.I)


def caller(ua):
    """A fixed kind of caller; nothing from the user agent itself is printed (public logs)."""
    if isinstance(ua, list):
        ua = " ".join(x for x in ua if isinstance(x, str))
    if not isinstance(ua, str) or not ua.strip():
        return "no user agent"
    if ua.lower().startswith("python-urllib"):
        return "python urllib (dash-snapshot probe and other Forge scripts)"
    if re.match(r"node|undici", ua, re.I):
        return "node (lh CLI or other node script)"
    if CRAWLER.search(ua):
        return "search or AI crawler"
    if TOOL.search(ua):
        return "scanner or script tool"
    if BROWSER.match(ua):
        return "browser"
    return "other"


def request_report(st, events, cut):
    """Lines: request records found in the deployment's events. Vercel documents this endpoint as build logs, so
    the records may be partial or absent; this counts what is there and says so, and is not a CPU attribution."""
    if st != 200:
        return [f"request records: unavailable (HTTP {st})"]
    reqs = []
    for e in events:
        pl = e.get("payload") if isinstance(e, dict) else None
        px = pl.get("proxy") if isinstance(pl, dict) else None
        if isinstance(px, dict) and ms(px.get("timestamp")) is not None:
            reqs.append(px)
    note = " (response cut at the size limit: partial)" if cut else ""
    if not reqs:
        return [f"request records: none among {len(events)} deployment events{note} (an empty sample, not zero traffic)"]
    t0, t1 = min(p["timestamp"] for p in reqs), max(p["timestamp"] for p in reqs)
    out = [f"request records in deployment events (a sample, maybe partial; counts are not CPU){note}: {len(reqs)} "
           f"from {time.strftime('%m-%d %H:%M', time.gmtime(t0 / 1000))} to "
           f"{time.strftime('%m-%d %H:%M', time.gmtime(t1 / 1000))} UTC"]
    for title, key in (("by kind of caller", lambda p: caller(p.get("userAgent"))),
                       ("by route", lambda p: f"{method(p.get('method'))} {route(p.get('path'))}"),
                       ("by status", lambda p: str(p["statusCode"]) if type(p.get("statusCode")) is int else "?"),
                       ("by cache", lambda p: p["vercelCache"] if p.get("vercelCache") in
                        ("BYPASS", "HIT", "MISS", "PRERENDER", "REVALIDATED", "STALE") else "?"),
                       ("by hour (UTC)", lambda p: time.strftime("%m-%d %H", time.gmtime(p["timestamp"] / 1000)))):
        n = {}
        for p in reqs:
            k = key(p)
            n[k] = n.get(k, 0) + 1
        out.append(title + ":")
        items = sorted(n.items())[-48:] if title.startswith("by hour") else sorted(n.items(), key=lambda kv: -kv[1])
        out += [f"  {c:5d}  {k}" for k, c in items]
    return out


def deployment_events(token, uid, dl, hours=24):
    since = int((time.time() - hours * 3600) * 1000)
    st, text, cut = get_raw(f"/v3/deployments/{uid}/events?direction=backward&limit=5000&since={since}", token, dl)
    if st != 200:
        return st, [], cut
    try:
        v = json.loads(text)
        v = [v] if isinstance(v, dict) else v   # a one-event stream parses as a single object
        events = [e for e in v if isinstance(e, dict)] if isinstance(v, list) else []
        cut = cut or not isinstance(v, list) or len(events) < len(v)   # dropped items: partial
    except ValueError:
        events, bad = jsonl(text)   # the stream variant: one event per line
        cut = cut or bad > 0
    return st, events, cut


def lines(r, end, cap=1 << 16):
    """Lines of a streamed body until END; read1 returns what has arrived, so a slow drip cannot hold past END.
    A line longer than CAP is dropped."""
    buf = b""
    while time.monotonic() < end:
        chunk = r.read1(1 << 16)
        if not chunk:
            return
        buf += chunk
        *done, buf = buf.split(b"\n")
        for line in done:
            if len(line) <= cap:
                yield line
        if len(buf) > cap:
            buf = b""


def stream_logs(token, path, seconds, dl):
    """Read the live runtime-log stream for SECONDS within the deadline. A quiet stream times out a read and leaves
    the connection unusable (run 51727970385: OSError "cannot read from timed out object" after 11 s, nothing
    printed), so reopen it, backing off 1, 2, 4 s when it fails at once."""
    counts, rows, seen, ids, err, opens, back = {}, [], 0, set(), None, 0, 1.0
    end = time.monotonic() + min(seconds, dl.left(reserve=10))
    while time.monotonic() < end and opens < 40:
        opens += 1
        t_open = time.monotonic()
        req = urllib.request.Request(VERCEL + path, headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                for line in lines(r, end):
                    if seen >= 20000:
                        break
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    rid = rec.get("rowId")
                    if not (isinstance(rid, str) or type(rid) is int):
                        rid = None   # only a string or integer id is deduped; anything else is counted as is
                    if rid is not None:
                        if rid in ids:
                            continue
                        ids.add(rid)
                    seen += 1
                    st = rec.get("responseStatusCode") if type(rec.get("responseStatusCode")) is int else ""
                    k = f"{method(rec.get('requestMethod'))} {route(rec.get('requestPath'))} {st}"
                    counts[k] = counts.get(k, 0) + 1
                    row = log_row(rec)
                    if row:
                        rows.append(row)
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            break
        except (socket.timeout, TimeoutError, OSError, urllib.error.URLError, http.client.HTTPException) as e:
            err = type(e).__name__
        if seen >= 20000:
            break
        if time.monotonic() - t_open < 2:   # failed or ended at once: back off within the window
            time.sleep(min(back, max(0.0, end - time.monotonic())))
            back = min(back * 2, 4.0)
        else:
            back = 1.0
    return seen, counts, rows, err


SEARCH_ORDER = ["tavily", "exa", "brave", "jina", "firecrawl"]   # first listed is tried first
CRAWL_ORDER = ["firecrawl", "exa", "jina", "naive"]              # jina's reader also works without a key


def search_settings(env):
    """Only providers whose key exists, so LobeHub never offers a search that cannot work."""
    has = {n for n in SEARCH_ORDER if env.get(f"HAS_{n.upper()}") == "true"}
    search = ",".join(n for n in SEARCH_ORDER if n in has)
    crawl = ",".join(n for n in CRAWL_ORDER if n in has or n in ("jina", "naive"))
    return search, crawl


def jwks():
    """An RS256 key pair as a JWKS JSON string (LobeHub's JWKS_KEY), made by Node's crypto (on every runner)."""
    js = ("const c=require('crypto');const {privateKey}=c.generateKeyPairSync('rsa',{modulusLength:2048});"
          "const k=privateKey.export({format:'jwk'});k.alg='RS256';k.use='sig';k.kid=c.randomUUID();"
          "process.stdout.write(JSON.stringify({keys:[k]}))")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    keys = json.loads(out)["keys"]
    assert keys[0]["kty"] == "RSA" and keys[0].get("d"), "not a private RSA JWK"
    return out


def neon_org(ntoken):
    """Neon accounts now belong to an organization, and listing or creating projects must name it (2nd run: HTTP 400
    on GET /projects). The account's one organization, or NEON_ORG_ID; its id is never printed."""
    if os.environ.get("NEON_ORG_ID"):
        return os.environ["NEON_ORG_ID"]
    st, j = call(NEON, "/users/me/organizations", ntoken)
    orgs = j.get("organizations", []) if st == 200 else []
    if len(orgs) > 1:
        sys.exit(f"{len(orgs)} Neon organizations: set NEON_ORG_ID to choose one")
    return orgs[0]["id"] if orgs else None


def neon_url(ntoken):
    org = neon_org(ntoken)
    st, j = call(NEON, "/projects" + (f"?org_id={org}" if org else ""), ntoken)
    if st != 200:
        sys.exit(f"neon list: HTTP {st} {str(j.get('message', ''))[:160]}")
    proj = next((p for p in j.get("projects", []) if p.get("name") == PROJECT), None)
    if proj is None:
        body = {"name": PROJECT, "region_id": NEON_REGION, **({"org_id": org} if org else {})}
        st, j = call(NEON, "/projects", ntoken, "POST", {"project": body})
        if st not in (200, 201):
            sys.exit(f"neon create: HTTP {st} {str(j.get('message', ''))[:120]}")
        return j["connection_uris"][0]["connection_uri"], True
    st, j = call(NEON, f"/projects/{proj['id']}/connection_uri?database_name=neondb&role_name=neondb_owner", ntoken)
    if st != 200:
        sys.exit(f"neon connection uri: HTTP {st}")
    return j["uri"], False


def resolve_team(token):
    """The account's one team, if it has exactly one; its id and slug are never printed (they can carry a name)."""
    global TEAM
    st, j = call(VERCEL, "/v2/teams", token)
    teams = j.get("teams", []) if st == 200 else []
    if len(teams) == 1:
        TEAM = teams[0]["id"]
    elif len(teams) > 1:
        sys.exit(f"{len(teams)} Vercel teams: set VERCEL_TEAM_ID to choose one")
    TEAM = os.environ.get("VERCEL_TEAM_ID") or TEAM


def logs(token, pid, a):
    """Usage first (what counts against the Hobby allowance), then request records, then the live stream. GET only,
    one deadline for all of it (workbench-logs: timeout-minutes 5)."""
    dl = Deadline(220)
    st, rows, cut = charges(token, dl)
    print("\n".join(usage_report(rows)) if st == 200 else f"billing usage: unavailable (HTTP {st})", flush=True)
    if cut:
        print("billing usage: INCOMPLETE (response cut, unreadable lines or row limit): totals are a lower bound",
              flush=True)
    st, text, _ = get_raw(f"/v6/deployments?projectId={pid}&target=production&limit=1", token, dl)
    try:
        j = json.loads(text) if st == 200 else {}
    except ValueError:
        j = {}
    deps = j.get("deployments") if isinstance(j, dict) else None
    dep = deps[0] if isinstance(deps, list) and deps and isinstance(deps[0], dict) else {}
    if not isinstance(dep.get("uid"), str) or not re.fullmatch(r"dpl_[A-Za-z0-9]{8,64}", dep["uid"]):
        sys.exit(f"no production deployment found (HTTP {st})")
    deps = [dep]
    st, events, cut = deployment_events(token, deps[0]["uid"], dl)
    print("\n".join(request_report(st, events, cut)), flush=True)
    path = f"/v1/projects/{pid}/deployments/{deps[0]['uid']}/runtime-logs" + (f"?teamId={TEAM}" if TEAM else "")
    try:
        want = min(float(a[1]) if len(a) > 1 else 25.0, 200.0)
    except ValueError:
        want = 25.0
    seen, counts, rows, err = stream_logs(token, path, want, dl)
    state = deps[0].get("state") if deps[0].get("state") in ("READY", "ERROR", "BUILDING", "QUEUED", "CANCELED") else "?"
    print(f"live stream: deployment {state}; {seen} records in up to {want:g} s; {len(rows)} warning/error rows"
          + (f"; last stream error {err}" if err else ""))
    for k, n in sorted(counts.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {n:4d}  {k}")
    print("\n".join(rows[-80:]))
    return 1 if err and err.startswith("HTTP ") and not seen else 0


def wall(signum, frame):
    print("stopped at the 270 s wall: what is above is partial", flush=True)
    os._exit(124)   # red, like the job timeout it replaces: a partial report must not read as a complete one


def main(a):
    global CALL_TIMEOUT
    token = vtoken()
    if a[:1] == ["logs"]:
        CALL_TIMEOUT = 20   # team + project lookups: at most 40 s before logs()' own 220 s deadline (job limit 300 s)
    resolve_team(token)
    if a[0] == "logs":   # read only: never create a project on a failed lookup
        st, j = call(VERCEL, f"/v9/projects/{PROJECT}", token)
        if st == 200 and not isinstance(j.get("id"), str):
            st = 0
        if st != 200:
            sys.exit(f"vercel project lookup: HTTP {st}")
        return logs(token, j["id"], a)
    pid, made = project_id(token)
    if a[0] == "project":
        print(f"vercel project {PROJECT}: {'created' if made else 'exists'}")
        return 0
    have = env_keys(token, pid)
    if a[0] == "neon":
        if "DATABASE_URL" in have:
            print("DATABASE_URL: already set, kept"); return 0
        uri, created = neon_url(os.environ.get("NEON_API_KEY") or sys.exit("NEON_API_KEY is not set"))
        put_env(token, pid, "DATABASE_URL", uri, kind="encrypted")   # the build's migration step needs it (vercel pull)
        print(f"DATABASE_URL: set (neon project {'created' if created else 'existing'})")
        return 0
    if a[0] == "env":   # `--build`: the build must read it too (3rd run: S3_ENDPOINT empty at build, "Invalid URL")
        v = os.environ.get(a[2], "")
        if not v:
            print(f"{a[1]}: {a[2]} not set, skipped"); return 0
        put_env(token, pid, a[1], v, kind="encrypted" if "--build" in a[3:] else "sensitive")
        print(f"{a[1]}: set from {a[2]}")
        return 0
    if a[0] == "gen":
        if a[1] in have:
            print(f"{a[1]}: already set, kept (changing it would sign everyone out or lose stored keys)"); return 0
        v = base64.b64encode(secrets.token_bytes(32)).decode() if a[2] == "secret32" else jwks()
        put_env(token, pid, a[1], v)
        print(f"{a[1]}: generated and set")
        return 0
    if a[0] == "domain":
        st, j = call(VERCEL, f"/v10/projects/{pid}/domains", token, "POST", {"name": a[1]})
        if st not in (200, 201, 409):
            sys.exit(f"vercel domain {a[1]}: HTTP {st} {str(j.get('error', {}).get('message', ''))[:160]}")
        st, j = call(VERCEL, f"/v9/projects/{pid}/domains/{a[1]}", token)
        print(f"{a[1]}: attached, verified={j.get('verified')}")
        return 0
    if a[0] == "url":   # never prints other aliases: they carry the account's name (public logs)
        st, j = call(VERCEL, f"/v9/projects/{pid}", token)
        prod = (j.get("targets") or {}).get("production") or {}
        al = prod.get("alias") or []
        print(f"latest production deployment: {prod.get('readyState')}")
        print(f"{PROJECT}.vercel.app points at this project: {'yes' if f'{PROJECT}.vercel.app' in al else 'no'}")
        print(f"https://{DOMAIN}" if DOMAIN in al else f"{DOMAIN} is not yet on the latest deployment")
        return 0
    if a[0] == "search":
        search, crawl = search_settings(os.environ)
        if search:
            put_env(token, pid, "SEARCH_PROVIDERS", search, kind="plain")
        put_env(token, pid, "CRAWLER_IMPLS", crawl, kind="plain")
        print(f"SEARCH_PROVIDERS: {search or 'none (no search key yet)'}; CRAWLER_IMPLS: {crawl}")
        return 0
    if a[0] == "set":
        put_env(token, pid, a[1], a[2], kind="plain")
        print(f"{a[1]}: set")
        return 0
    sys.exit("usage: see the docstring")


if __name__ == "__main__":
    if sys.argv[1:2] == ["logs"]:   # here, not in main(): an import (the tests) never arms a real alarm
        signal.signal(signal.SIGALRM, wall)
        signal.alarm(270)   # a hard wall: 30 s inside the job limit; a blocking DNS lookup may delay it by its own timeout
    sys.exit(main(sys.argv[1:]))
