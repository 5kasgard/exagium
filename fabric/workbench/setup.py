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
import base64, http.client, json, os, re, secrets, socket, subprocess, sys, time, urllib.error, urllib.request

PROJECT = "forge-workbench"
DOMAIN = "workbench.exagium.xyz"   # forge-workbench.vercel.app served another site (owner, 2026-11-25: 404s)
NEON_REGION = "aws-ap-southeast-2"   # Sydney, nearest to the owner
VERCEL = "https://api.vercel.com"
NEON = "https://console.neon.tech/api/v2"


TEAM = None   # Vercel Hobby accounts live in a personal team; API calls must name it (first run: 403 on create)


def call(base, path, token, method="GET", body=None):
    if base == VERCEL and TEAM:
        path += ("&" if "?" in path else "?") + "teamId=" + TEAM
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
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
    """One line for a log record worth seeing (warning or worse, or an HTTP error), else None."""
    st = r.get("responseStatusCode") or 0
    if r.get("level") not in ("warning", "error", "fatal") and st < 400:
        return None
    path = (r.get("requestPath") or "").split("?")[0]
    when = time.strftime("%H:%M:%S", time.gmtime((r.get("timestampInMs") or 0) / 1000))
    return redact(f"{when} {r.get('level')} {r.get('requestMethod', '')} {path} {st} {(r.get('message') or '')[:400]}")


FUNCTIONS = "Vercel Functions"


def charges(token, days=35):
    """Vercel's FOCUS billing rows (JSONL, one per day, product and project) for the last DAYS days, or (status, [])."""
    now = time.time()
    frm = time.strftime("%Y-%m-%dT00:00:00.000Z", time.gmtime(now - days * 86400))
    to = time.strftime("%Y-%m-%dT00:00:00.000Z", time.gmtime(now + 86400))
    path = f"/v1/billing/charges?from={frm}&to={to}" + (f"&teamId={TEAM}" if TEAM else "")
    req = urllib.request.Request(VERCEL + path, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            body = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, []
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        return 0, []
    rows = []
    for line in body.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return 200, rows


def usage_report(rows):
    """Lines: Functions usage per product and project over the window, then this project's Active CPU per day.
    Other projects are numbered, not named (public logs)."""
    names, out, per_day, totals = {}, [], {}, {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        if r.get("x_ServiceCategory") != FUNCTIONS and "CPU" not in (r.get("ServiceName") or ""):
            continue
        tags = r.get("Tags") if isinstance(r.get("Tags"), dict) else {}
        pname = tags.get("ProjectName") or "?"
        label = PROJECT if pname == PROJECT else names.setdefault(pname, f"other project {len(names) + 1}")
        svc, unit = r.get("ServiceName") or "?", r.get("ConsumedUnit") or ""
        try:
            q = float(r.get("ConsumedQuantity") or 0)
        except (TypeError, ValueError):
            continue
        totals[(svc, unit, label)] = totals.get((svc, unit, label), 0) + q
        if label == PROJECT and "CPU" in svc:
            day = (r.get("ChargePeriodStart") or "")[:10]
            per_day[day] = per_day.get(day, 0) + q
    if not totals:
        return ["no Vercel Functions rows in the billing data"]
    out.append("Vercel Functions usage by product and project (whole window):")
    for (svc, unit, label), q in sorted(totals.items(), key=lambda kv: (kv[0][0], -kv[1])):
        out.append(f"  {svc:32s} {label:20s} {q:14.3f} {unit}")
    if per_day:
        out.append(f"{PROJECT} Active CPU per day (days start 00:00 America/Los_Angeles):")
        for day in sorted(per_day):
            out.append(f"  {day} {per_day[day]:12.3f}")
    return out


BOT = re.compile(r"bot|crawl|spider|scan|curl|wget|go-http|python-requests|zgrab|masscan|censys|expanse|nuclei|"
                 r"httpx|okhttp|headless|scrapy|axios|libwww|java/|petalbot|semrush|ahrefs|bytespider|gptbot|claude",
                 re.I)


def caller(ua):
    """A kind of caller from a user agent; never the user agent itself (it can identify the owner's devices)."""
    ua = ua or ""
    if not ua:
        return "no user agent"
    if "python-urllib" in ua.lower():
        return "python urllib (Forge jobs)"
    if re.search(r"\bnode\b|undici|lobehub|\blh\b", ua, re.I):
        return "node or lh CLI (Forge jobs)"
    if BOT.search(ua):
        hit = next((t for t in re.split(r"[ ;()+,]", ua) if BOT.search(t)), "?")
        return "bot or scanner: " + safe_name(hit.split("/")[0] or hit)
    if ua.startswith("Mozilla/"):
        return "browser"
    return "other: " + safe_name(re.split(r"[/ ;(]", ua)[0])


def safe_name(token):
    """A product name from a user agent, or '?' when it could carry anything personal (an @, a long digit run)."""
    token = re.sub(r"[^A-Za-z0-9._-]", "", token)[:30]
    return "?" if not token or "@" in token or re.search(r"\d{5,}", token) else token


def path_class(path):
    path = (path or "").split("?")[0]
    parts = [p for p in path.split("/") if p][:2]
    return redact("/" + "/".join(parts))[:60]


def request_report(events):
    """Lines: requests found in the deployment's events, by hour, path, status and kind of caller."""
    reqs = [(e.get("payload") or {}).get("proxy") for e in events if isinstance(e, dict)]
    reqs = [p for p in reqs if isinstance(p, dict) and isinstance(p.get("timestamp"), (int, float))]
    if not reqs:
        kinds = {}
        for e in events:
            e = e if isinstance(e, dict) else {}
            kinds[e.get("type")] = kinds.get(e.get("type"), 0) + 1
        return [f"no request records in the deployment's events ({len(events)} events: {kinds})"]
    t0, t1 = min(p["timestamp"] for p in reqs), max(p["timestamp"] for p in reqs)
    out = [f"{len(reqs)} requests from {time.strftime('%m-%d %H:%M', time.gmtime(t0 / 1000))} to "
           f"{time.strftime('%m-%d %H:%M', time.gmtime(t1 / 1000))} UTC"]
    ua = lambda p: p.get("userAgent") if isinstance(p.get("userAgent"), str) else " ".join(p.get("userAgent") or [])
    for title, key in (("by kind of caller", lambda p: caller(ua(p))),
                       ("by path", lambda p: f"{p.get('method', '')} {path_class(p.get('path'))}"),
                       ("by status", lambda p: str(p.get("statusCode") or "?")),
                       ("by cache", lambda p: p.get("vercelCache") or "?"),
                       ("by hour (UTC)", lambda p: time.strftime("%m-%d %H", time.gmtime(p["timestamp"] / 1000)))):
        n = {}
        for p in reqs:
            k = key(p)
            n[k] = n.get(k, 0) + 1
        out.append(title + ":")
        items = sorted(n.items()) if title.startswith("by hour") else sorted(n.items(), key=lambda kv: -kv[1])[:25]
        out += [f"  {c:5d}  {k}" for k, c in items]
    return out


def deployment_events(token, uid, hours=24):
    """The deployment's events since HOURS ago, or (status, []): never raises (the live stream still runs)."""
    since = int((time.time() - hours * 3600) * 1000)
    try:
        st, j = call(VERCEL, f"/v3/deployments/{uid}/events?direction=backward&limit=-1&since={since}", token)
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError):
        return 0, []
    return st, (j if isinstance(j, list) else [])


def stream_logs(token, path, seconds):
    """Read the live runtime-log stream for SECONDS. A quiet stream times out a read and leaves the connection
    unusable (2026-12-25: OSError "cannot read from timed out object" after 11 s, nothing printed), so reopen it."""
    rows, seen, paths, ids, end, err, opens = [], 0, {}, set(), time.time() + seconds, None, 0
    while time.time() < end and opens < 40:   # 40 opens: a 10 s quiet read each covers a 300 s window (job limit 5 min)
        opens += 1
        req = urllib.request.Request(VERCEL + path, headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                while time.time() < end:
                    line = r.readline()
                    if not line:
                        break
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    rid = rec.get("rowId")
                    if rid is not None:
                        if rid in ids:
                            continue
                        ids.add(rid)
                    seen += 1
                    k = f"{(rec.get('requestPath') or '').split('?')[0][:60]} {rec.get('responseStatusCode') or ''}"
                    paths[k] = paths.get(k, 0) + 1
                    row = log_row(rec)
                    if row:
                        rows.append(row)
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            break
        except (socket.timeout, TimeoutError, OSError, urllib.error.URLError, http.client.HTTPException) as e:
            err = type(e).__name__
            time.sleep(1)   # a connection that fails at once must not hammer the API for the whole window
            continue   # quiet for 10 s (or cut): open the stream again until the window ends
    return seen, paths, rows, err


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
    """Usage first (what counts against the Hobby allowance), then requests, then the live stream. GET only."""
    st, rows = charges(token)
    print("\n".join(usage_report(rows)) if st == 200 else f"billing usage: unavailable (HTTP {st})")
    st, j = call(VERCEL, f"/v6/deployments?projectId={pid}&target=production&limit=1", token)
    deps = j.get("deployments") or []
    if not deps:
        sys.exit(f"no production deployment (HTTP {st})")
    st, events = deployment_events(token, deps[0]["uid"])
    print("\n".join(request_report(events)) if st == 200 else f"request history: unavailable (HTTP {st})", flush=True)
    path = f"/v1/projects/{pid}/deployments/{deps[0]['uid']}/runtime-logs" + (f"?teamId={TEAM}" if TEAM else "")
    seen, paths, rows, err = stream_logs(token, path, float(a[1] if len(a) > 1 else 25))
    if err and err.startswith("HTTP ") and not seen:
        sys.exit(f"runtime logs: {err}")
    print(f"deployment state {deps[0].get('state')}; {seen} live log records; {len(rows)} warning/error rows"
          + (f"; last stream error {err}" if err else ""))
    for k, n in sorted(paths.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {n:4d}  {redact(k)}")
    print("\n".join(rows[-80:]))
    return 0


def main(a):
    token = vtoken()
    resolve_team(token)
    if a[0] == "logs":   # read only: never create a project on a failed lookup
        st, j = call(VERCEL, f"/v9/projects/{PROJECT}", token)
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
    sys.exit(main(sys.argv[1:]))
