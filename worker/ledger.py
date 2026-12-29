"""Budget ledger for the free workers (queue P8; logs usage per call for the pools it uses, part of Q22).

python3 worker/ledger.py reserve WT RUN_ID POOL:CALLS[:NEURONS_EACH][,...]   # exit 2 if a cap would be passed
python3 worker/ledger.py record WT RUN_ID CALLS_JSONL                     # actual usage of each call, appended
python3 worker/ledger.py check WT POOL:CALLS[,...]                        # no write: exit 2 if the reservation would fail

WT is a worktree of the "worker-runs" branch. ledger/YYYY-MM-DD.json holds, per pool, calls reserved and calls,
tokens and neurons used. A run checks headroom before it claims, then reserves calls before it calls (a commit; git refuses a
second concurrent push, so two runs can't both take the last share). Calls made are counted exactly, and a run's reserved calls are held as "pending_calls" until it records, then released; neurons are a projection
(per job type) held as "pending" until the run records its actual use, then replaced by it; the cap applies to actual plus
pending, so one run can overshoot by the difference between its projection and its use. Caps are half of each pool's measured daily allowance, so the other half stays for
chats, reviews and probes (P8, "coexists with chat sessions"):
  cloudflare 10,000 neurons/day (measured: 560-780 per long review, router-runs reviews/44253058538, 44257135013)
  -> cap 5,000 neurons; its calls are not limited by Cloudflare, so the call cap is only a backstop (500);
  nvidia (NIM): no daily limit is published and the credit system ended (NVIDIA staff, Sep 2025); the stated limit is
  about 40 requests a minute per key (forum, Jun 2026); bench-5 measured a bucket of about 220 that refills at about 8 a
  minute (project doc forge-free-pools). The old cap of 40 a day read a per-minute figure as daily and stopped both
  the worker and P5 (2026-11-19, 36 of 40 used by midday). Cap 400 a day: far under the measured refill (about
  11,000 a day), kept low because the terms are for development and evaluation; groq 1,000 requests/day -> cap 500.
  Paid pools are not listed, so the worker can't reserve them.
"""
import math, datetime as dt, json, os, subprocess, sys

BRANCH = "worker-runs"
CAPS = {"cloudflare": {"calls": 500, "neurons": 5000}, "nvidia": {"calls": 1000}, "groq": {"calls": 500},   # nvidia 400 -> 1,000 (owner 2026-11-20; under 10% of the measured ~11,000/day refill)
        "openrouter": {"calls": 500},
        "openrouter_paid": {"calls": 100, "usd": 0.25},
        "anthropic": {"calls": 200, "usd": 0.30}}   # the owner's Claude API credit ($9.16 on 2026-11-20): $0.30 a day lasts a month   # owner 2026-11-20: paid fallbacks allowed, cost-effective, under a
# daily dollar cap; the spec's third field is the estimate per call in thousandths of a dollar (openrouter_paid:2:5 = 2 calls
# at $0.005); actual cost comes from OpenRouter's usage.cost, or the estimate when a reply carries none   # free models: the account has 1,000 a day (GET /api/v1/key, run or-key 2026-11-20:
# is_free_tier false, free_model_daily_requests limit 1000; $10 credit, $0 spent). The old cap of 30 assumed 50 a day.
# Half, as for the other pools, leaves the rest for the owner's chats and probes
ROLLING_NEURONS = 9000   # Cloudflare enforces its 10,000 on a rolling 24 h window, not at 00:00 UTC as its docs say:
# refused at 06:09Z on 2026-11-20 with 2,405 neurons used that UTC day (10,528 in the 24 h before), served again at
# 07:26Z (about 9,725 in the 24 h before) and at 09:16Z (account analytics, aiInferenceAdaptiveGroups); 1,000 left for
# calls the ledger does not see
EST_NEURONS = 1000   # default per Cloudflare call when the caller gives none (long reviews measured 560-780)


# Department budgets (owner 2026-12-16: each department its own budget and cap, and a whole-system cap, so shares can be
# changed by data). A department is the run id's leading word (worker, split, tier, propose, gen, classify, ...). The
# shares are data, not code: ledger/budget.json on the worker-runs branch, {"system": {"usd": X}, "shares": {pool:
# {dept: fraction}}}. A share is a guarantee, not a wall: a department may use any capacity that no other department's
# unused guarantee is holding (guaranteed minimum plus shared burst, so nothing idles while work waits). With no
# budget file the behaviour is exactly the per-pool caps above. Why guarantees: the published "budget-splitting trap"
# (arXiv 2609.02889: uniform splits across components lost to concentrating budget on the component that earns it)
# and knapsack/shadow-price allocation across pipeline phases (ZEBRA, arXiv 2605.20485) both point to shares set by
# measured value, which worker/budget.py proposes and a pre-registered test checks before they are used.
BUDGET = "budget.json"


def dept(run):
    m = __import__("re").match(r"[a-z]+", str(run or ""))
    return m.group(0) if m else "other"


def load_budget(wt):
    try:
        b = json.load(open(os.path.join(wt, "ledger", BUDGET)))
    except (OSError, ValueError):
        return {}
    return b if isinstance(b, dict) else {}


def dept_used(e, d, key):
    """A department's use of one pool today: recorded use plus what its runs still hold."""
    rec = ((e.get("by_dept") or {}).get(d) or {}).get(key, 0)
    held = {"calls": "pending_calls", "usd": "pending_usd", "neurons": "pending"}[key]
    return rec + sum(v for r, v in (e.get(held) or {}).items() if dept(r) == d)


def day_left(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    return 1.0 - (now.hour * 3600 + now.minute * 60 + now.second) / 86400.0


def budget_headroom(led, want, run, budget, now=None):
    """None if the run's department may take `want` under its pool shares and the whole-system dollar cap. Another
    department's unused guarantee is held in proportion to the UTC day still left (paced, as in budget-paced routing,
    arXiv 2604.00136): early on it protects that department, and by the day's end unused capacity is common again, so a
    quiet department never leaves the others idle."""
    d, left = dept(run), day_left(now)
    if run is None:   # check() before a claim has no run id: only the system cap; reserve() applies the shares (review 2026-12-16)
        budget = {"system": budget.get("system")}
    sysu = (budget.get("system") or {}).get("usd")
    if isinstance(sysu, (int, float)):
        spent = sum(float(e.get("usd", 0)) + sum((e.get("pending_usd") or {}).values()) for e in led.values() if isinstance(e, dict))
        add = sum(n * est / 1000 for pool, (n, est) in want.items() if "usd" in CAPS.get(pool, {}))
        if add and spent + add > sysu:
            return f"system: daily dollar cap reached (${spent:.4f} spent or held; cap ${sysu})"
    for pool, (n, est) in want.items():
        shares = (budget.get("shares") or {}).get(pool) or {}
        if not shares:
            continue
        e, cap = led.get(pool, {}), CAPS.get(pool, {})
        if e.get("calls") and "by_dept" not in e:   # written before per-department use was kept: shares can't be judged today
            continue
        for key, amount in (("calls", n), ("usd", n * est / 1000), ("neurons", n * est)):
            if key not in cap or not amount:
                continue
            held_by_others = left * sum(max(0.0, float(s) * cap[key] - dept_used(e, o, key)) for o, s in shares.items() if o != d)
            used_all = float(e.get(key, 0)) + sum((e.get({"calls": "pending_calls", "usd": "pending_usd", "neurons": "pending"}[key]) or {}).values())
            if used_all + amount + held_by_others > cap[key]:
                return (f"{pool}: department {d} would use capacity held for other departments ({key}: {used_all:.4g} used or "
                        f"held, {held_by_others:.4g} guaranteed to others, cap {cap[key]})")
    return None


def parse(spec):
    """POOL:CALLS[:NEURONS_EACH],... -> {pool: (calls, neurons each)}"""
    out = {}
    for x in spec.split(","):
        f = x.split(":")
        out[f[0]] = (int(f[1]), int(f[2]) if len(f) > 2 else EST_NEURONS)
    return out
TRIES = 5


def git(wt, *a, check=True):
    return subprocess.run(["git", "-C", wt, *a], capture_output=True, text=True, check=check)


def sync(wt):
    if git(wt, "fetch", "-q", "--depth", "5", "origin", BRANCH, check=False).returncode == 0:
        git(wt, "reset", "-q", "--hard", "FETCH_HEAD")


def day_path(wt):
    return os.path.join(wt, "ledger", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d") + ".json")


def push(wt, paths, msg):
    """Commit and push; on a failed push the local commit is undone, so the next try starts from the remote's state.
    Before 2026-12-30 a failed push left the commit in place: if the retry's fetch also failed (GitHub unreachable),
    record() found its own unpushed mark, took it for a replay and returned 0 with the usage never pushed, and reserve()
    booked the same reservation twice (backtest of 2026-12-29, blind test g041; still so on 9cab27b).
    The undo touches only this commit and `paths` (soft reset, then those paths back to the old HEAD), so unstaged and
    untracked edits elsewhere survive the undo itself (GPT's review of #983). That is not isolation: the commit takes
    anything already staged, and sync() at the start of each try resets tracked files to the remote when its fetch
    succeeds. Invariant: the ledger worktree is a clean one of its own (every workflow gives it one).
    It does not make a reservation exactly-once: if the remote took the push but the reply was lost, a later fetch shows
    the commit and a retry books again; that needs an id per operation."""
    base = git(wt, "rev-parse", "HEAD").stdout.strip()
    git(wt, "add", *paths)
    git(wt, "-c", "user.name=exagium-worker", "-c", "user.email=worker@exagium.invalid", "commit", "-qm", msg)
    if git(wt, "push", "-q", "origin", f"HEAD:{BRANCH}", check=False).returncode == 0:
        return True
    git(wt, "reset", "-q", "--soft", base)
    git(wt, "restore", f"--source={base}", "--staged", "--worktree", "--", *paths)
    return False


def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def rolling_neurons(wt, now=None):
    """Cloudflare neurons recorded in ledger/calls.jsonl in the 24 h before now."""
    now = now or dt.datetime.now(dt.timezone.utc)
    since, total = (now - dt.timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ"), 0.0
    try:
        with open(os.path.join(wt, "ledger", "calls.jsonl")) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("engine") == "cloudflare" and str(r.get("t", "")) >= since:
                    total += float((r.get("usage") or {}).get("neurons") or 0)
    except FileNotFoundError:
        pass
    return total


def headroom(led, want, rolling=0.0, run=None, budget=None):
    why = budget_headroom(led, want, run, budget) if budget else None
    if why:
        return why
    for pool, (n, est) in want.items():
        if pool not in CAPS:
            return f"pool {pool} is not a free pool the worker may use"
        e, cap = led.get(pool, {}), CAPS[pool]
        pending = sum((e.get("pending") or {}).values())   # projections of runs not yet recorded
        # calls made plus calls reserved by runs not yet recorded: a recorded run's unused reservation (a fallback pool
        # it never called) is released, as neurons are (2026-11-19: 20 Cloudflare calls reserved, 1 made, and the cap
        # stopped the worker). A ledger written before pending_calls existed counts only its recorded calls.
        used = e.get("calls", 0) + sum((e.get("pending_calls") or {}).values())
        if used + n > cap["calls"] or ("neurons" in cap and e.get("neurons", 0) + pending + n * est > cap["neurons"]):
            return f"{pool}: cap reached ({used} calls made or held, {e.get('neurons', 0):.0f} neurons used; cap {cap})"
        if "usd" in cap and e.get("usd", 0) + sum((e.get("pending_usd") or {}).values()) + n * est / 1000 > cap["usd"]:
            return f"{pool}: daily dollar cap reached (${e.get('usd', 0):.4f} spent; cap ${cap['usd']})"
        if pool == "cloudflare" and rolling + sum((e.get("pending") or {}).values()) + n * est > ROLLING_NEURONS:
            return f"cloudflare: {rolling:.0f} neurons in the last 24 h; the account's rolling allowance would be passed"
    return None


def check(wt, spec):
    sync(wt)
    why = headroom(load(day_path(wt)), parse(spec), rolling_neurons(wt), run=os.environ.get("LEDGER_RUN"), budget=load_budget(wt))
    print(why or "headroom ok")
    return 2 if why else 0


def calls_digest(calls):
    raw = json.dumps(calls, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def mark_recorded(led, run, calls):
    """Record one immutable payload per run; return False for an exact replay."""
    meta = led.setdefault("_meta", {})
    recorded = meta.setdefault("recorded_runs", {})
    digest = calls_digest(calls)
    prior = recorded.get(run)
    if prior is not None:
        if prior != digest:
            raise ValueError(f"{run}: a different usage payload was already recorded")
        return False
    recorded[run] = digest
    return True


MEASURE_DAYS, MEASURE_MIN = 14, 10   # the window and the fewest priced calls that replace a hand estimate (assumed: one
# fortnight covers the item mix seen in December; ten calls guard against a single cheap call setting it)


def measured(wt, run, want, now=None):
    """Hand-written per-call estimates replaced by the department's measured worst call, where there is a record.

    For each dollar-capped pool in `want`: the largest priced call (usage.cost) the run's department made on that pool in
    the last MEASURE_DAYS days of ledger/calls.jsonl, rounded up to the next thousandth of a dollar, when it has at
    least MEASURE_MIN priced calls; else the caller's estimate. Measured 2026-12-17 (calls.jsonl 12-03..12-16):
    tier reserved $0.004 a call against a measured worst of $0.00086 (19 calls held $0.076 for runs that spent at most
    $0.005) and was refused from 11:34Z on 12-16 while $0.06 of the cap was free; the coder reserved $0.004 a call
    against a measured worst of $0.008."""
    now = now or dt.datetime.now(dt.timezone.utc)
    since = (now - dt.timedelta(days=MEASURE_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    d, worst = dept(run), {}
    try:
        with open(os.path.join(wt, "ledger", "calls.jsonl")) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                cost = (r.get("usage") or {}).get("cost") if isinstance(r.get("usage"), dict) else None
                if (r.get("engine") in want and str(r.get("t", "")) >= since and dept(r.get("run") or "") == d
                        and isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0):
                    n, m = worst.get(r["engine"], (0, 0.0))
                    worst[r["engine"]] = (n + 1, max(m, float(cost)))
    except FileNotFoundError:
        return want
    out = {}
    for pool, (n, est) in want.items():
        k, m = worst.get(pool, (0, 0.0))
        out[pool] = (n, max(1, math.ceil(m * 1000))) if "usd" in CAPS.get(pool, {}) and k >= MEASURE_MIN else (n, est)
    return out


def reserve(wt, run, spec):
    sync(wt)
    want = measured(wt, run, parse(spec))
    if want != parse(spec):
        print(f"reservation per call from measured calls (thousandths of a dollar): {want}")
    for _ in range(TRIES):
        sync(wt)
        p = day_path(wt)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        led = load(p)
        why = headroom(led, want, rolling_neurons(wt), run=run, budget=load_budget(wt))
        if why:
            print(why)
            return 2
        for pool, (n, est) in want.items():
            if pool not in CAPS:
                print(f"pool {pool} is not a free pool the worker may use", file=sys.stderr)
                return 2
            e = led.setdefault(pool, {"reserved": 0, "calls": 0, "tokens": 0, "neurons": 0.0, "runs": []})
            cap = CAPS[pool]
            e.setdefault("neurons_reserved", 0)
            e["reserved"] += n   # cumulative, for the record; the cap uses calls made plus pending_calls
            e.setdefault("pending_calls", {})[run] = e.get("pending_calls", {}).get(run, 0) + n
            if "neurons" in cap:
                e["neurons_reserved"] += n * est
                e.setdefault("pending", {})[run] = e.get("pending", {}).get(run, 0) + n * est   # additive (Gemini F002); replaced by the actual use when the run is recorded
            if "usd" in cap:
                e.setdefault("pending_usd", {})[run] = e.get("pending_usd", {}).get(run, 0) + n * est / 1000
            e["runs"].append(run)
        json.dump(led, open(p, "w"), indent=1, sort_keys=True)
        if push(wt, [p], f"ledger: {run} reserves {spec}"):
            return 0
    return 1


def record(wt, run, calls_path):
    # A missing log means the run made no recorded call (it crashed or stopped early): record nothing and release its
    # reservation, rather than leave it pending for the rest of the UTC day (GLM F021: gen-, propose- runs leaked).
    calls = [json.loads(line) for line in open(calls_path) if line.strip()] if os.path.exists(calls_path) else []
    for _ in range(TRIES):
        sync(wt)
        p = day_path(wt)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        led = load(p)
        log = os.path.join(wt, "ledger", "calls.jsonl")
        if not calls and not any(run in (e.get(k) or {}) for e in led.values() if isinstance(e, dict)
                                 for k in ("pending", "pending_calls", "pending_usd")):
            return 0   # nothing made and nothing held: no commit
        try:
            if not mark_recorded(led, run, calls):
                return 0
        except ValueError:
            # a re-run of failed jobs reuses the run id with a different payload: count it under its own key rather
            # than drop it, so the caps never undercount spend (independent review 2026-11-24 of #108: fail-open)
            alt = f"{run}#{calls_digest(calls)[:12]}"
            print(f"ledger: {run} already recorded with another payload; recording this one as {alt}", file=sys.stderr)
            if not mark_recorded(led, alt, calls):
                return 0
        for c in calls:
            e = led.setdefault(c["engine"], {"reserved": 0, "calls": 0, "tokens": 0, "neurons": 0.0, "runs": []})
            u = c.get("usage") or {}
            n = int(u.get("requests") or 1)   # a paid retry is one record for two billed requests (audit 2026-11-21, R3 F2)
            e["calls"] += n
            e["tokens"] += int(u.get("total_tokens") or 0)
            e["neurons"] += float(u.get("neurons") or 0)
            usd = 0.0
            if c["engine"] in CAPS and "usd" in CAPS[c["engine"]]:
                est = (e.get("pending_usd") or {}).get(run, 0) / max(1, (e.get("pending_calls") or {}).get(run, 1))
                # A call the provider refused or never answered (non-2xx, or no status) is not billed: booking the
                # estimate for it spent the paid pool's daily cap on 403s (openrouter_paid booked $0.15-0.24 a day on
                # 12-15 Dec, every call a 403 "Key limit exceeded"; calls.jsonl).
                st = c.get("status")
                refused = isinstance(st, int) and st >= 400   # the provider answered and refused: not billed
                # no status (timeout, dropped connection) may still be billed: kept at the estimate, never under-counted;
                # a paid retry is one record for two requests, the first of which was answered and billed (engines.py)
                billable = n if not refused else max(0, n - 1)
                usd = float(u["cost"]) if isinstance(u.get("cost"), (int, float)) else billable * est
                e["usd"] = round(e.get("usd", 0) + usd, 6)
            bd = e.setdefault("by_dept", {}).setdefault(dept(run), {})
            bd["calls"] = bd.get("calls", 0) + n
            bd["neurons"] = round(bd.get("neurons", 0) + float(u.get("neurons") or 0), 3)
            if usd:
                bd["usd"] = round(bd.get("usd", 0) + usd, 6)
            (e.get("pending") or {}).pop(run, None)   # the projection gives way to the actual (release test, R2)
        for e in led.values():   # a reserved pool the run never called (a fallback not needed) releases its projection
            if isinstance(e, dict):
                (e.get("pending") or {}).pop(run, None)
                (e.get("pending_calls") or {}).pop(run, None)   # its reserved calls likewise give way to the calls made
                (e.get("pending_usd") or {}).pop(run, None)
        json.dump(led, open(p, "w"), indent=1, sort_keys=True)
        with open(log, "a") as f:
            for c in calls:
                extra = {k: c[k] for k in ("slot", "parse_ok") if k in c}
                f.write(json.dumps({k: c.get(k) for k in ("t", "engine", "model", "ok", "status", "latency_s", "usage")}
                                   | {"run": run} | extra) + "\n")
        if push(wt, [p, log], f"ledger: {run} used {len(calls)} call(s)"):
            return 0
    return 1


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        sys.exit(reserve(a[1], a[2], a[3]) if a[0] == "reserve" else check(a[1], a[2]) if a[0] == "check" else record(a[1], a[2], a[3]))
    except subprocess.CalledProcessError as e:
        print("FAILURE", e, e.stderr, file=sys.stderr)
        sys.exit(3)
