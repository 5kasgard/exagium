"""Backlog lanes (owner 2026-11-25: no pile of refused or hidden work that is put aside and forgotten as the queue grows).

Every item that is not done gets exactly one lane: who moves it next, and since when it has waited. An item no lane
takes is an ORPHAN; an item older than its lane's limit is STALE. Both are printed first and make the exit code 1, so
a pile cannot grow unseen. Pure on queue.json (no network, no writes).

  python3 -I worker/backlog.py QUEUE_JSON [--json OUT]

Lanes, each with the job that consumes it:
  worker          ready() now: the free worker (worker.yml)
  splitter        split.candidates(): make-work / the idle job (worker/split.py)
  gate            proposed: the generator's decision model (worker/generate.py, split.regate)
  review          review / escalated, and taken() names the automated part that moves it (tier, pr-sync or drain); one
                  that none of them selects is an orphan
  in progress     claimed by a worker (lease: queue_ops.expire)
  scheduled       an experiment job running (dispatch_experiments.py)
  blocked         waits on its blockers; an orphan if a blocker is parked or itself an orphan
  claude          open work no automatic job takes (the splitter found nothing worker-sized, or no job type fits):
                  the Claude shift, oldest first within value
  owner-only      transitions.OWNER_ONLY categories only (needs a reason starting "owner-only:" or an owner hold)
  parked          closed with a recorded reason; a resplit child whose parent is still moving is not a dead end
  wake            a deferred item whose wake condition is met: reopened by the Claude shift (decide_open, reason
                  naming the condition); flagged STALE at once so the shift and the dashboard see it
Deferred items (parked_reason "deferred-until: ..." or a `wake` field) must carry machine-checkable wake conditions,
any of which reopens the item (owner 2026-12-03: parking must not become forgetting):
  {"item": "P7c", "status": ["open", "done"]}   that item has reached one of these statuses
  {"filed": "approval gate|human approval"}    an item filed after this one was parked has a title matching this regex
  {"after": "2026-12-31"}                      a review date (the backstop for conditions no script can see)
A deferred item with no wake list, an unknown kind, a bad regex or a missing item id is an ORPHAN, not quietly parked.
Limits (days in lane before STALE) are guesses, labelled so, until a week of lane ages is measured.
"""
import datetime as dt, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queue_ops as Q  # noqa: E402
import transitions as T  # noqa: E402

LIMIT_DAYS = {"worker": 2, "splitter": 3, "gate": 2, "review": 2, "in progress": 1, "scheduled": 2, "blocked": 14,
              "claude": 7, "owner-only": 14}   # guesses (2026-11-25), to be set from measured lane ages
# A touched path that names one file (has an extension, no wildcard, no directory slash at the end, no prose).
FILE = re.compile(r"[A-Za-z0-9_./-]*[A-Za-z0-9_-]\.[A-Za-z0-9]{1,5}")
HOLD = re.compile(r"owner[^.]{0,40}(add to the queue only|do not start until|no work yet)", re.I)


def ts(s):
    """An aware UTC datetime, or None. A time with no zone is read as UTC (review 47094427367: comparing it with an
    aware time raised TypeError)."""
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def since(i):
    """When the item entered its present state: its last run, else when it was filed."""
    rs = i.get("runs") or []
    # aged_from: set once (2026-11-25) on items with no run and no filed date, so their wait is counted from then, not hidden
    for t in ([rs[-1].get("at")] if rs else []) + [i.get("filed_at"), i.get("generated_at"), i.get("aged_from")]:
        if t and ts(t):
            return ts(t)
    return None


def parked_reason(i):
    """Return i['parked_reason'] when it is a non-empty string, else None. Pure."""
    pr = i.get("parked_reason")
    return pr if isinstance(pr, str) and pr != "" else None


def parked_at(i):
    """When the item was parked: its last run that moved it to parked, else its last run, else when it was filed."""
    rs = i.get("runs") or []
    for r in reversed(rs):
        if r.get("to") == "parked" and ts(r.get("at") or ""):
            return ts(r["at"])
    return since(i)


def wake_state(i, by, items, now):
    """For a deferred parked item: ("due", why) if a wake condition is met, ("watched", why) if all are checkable and none
    is met, ("unwatched", why) if the item cannot be watched by a script. None if the item is not deferred. Pure."""
    conds = i.get("wake")
    deferred = str(i.get("parked_reason") or "").lower().startswith("deferred-until")
    if conds is None and not deferred:
        return None
    if not isinstance(conds, list) or not conds:
        return "unwatched", "deferred with no wake conditions"
    since_park = parked_at(i)
    pending = []
    for c in conds:
        if not isinstance(c, dict) or len(c) != (2 if "item" in c else 1):
            return "unwatched", f"bad wake condition {c!r}"
        if "item" in c:
            other, want = by.get(c["item"]), c.get("status")
            if other is None or not isinstance(want, list) or not want or not set(want) <= set(T.STATES):
                return "unwatched", f"wake condition names a missing item or bad statuses: {c!r}"
            if other.get("status") in want:
                return "due", f"{c['item']} is {other['status']}"
            pending.append(f"{c['item']} in {'/'.join(want)}")
        elif "filed" in c:
            if since_park is None:   # without a park date "filed after" cannot be judged: say so, never stay silent
                return "unwatched", "a 'filed' wake condition needs a park date (a run or filed_at)"
            try:
                rx = re.compile(str(c["filed"]), re.I)
            except re.error:
                return "unwatched", f"bad wake regex {c['filed']!r}"
            for o in items:
                t = ts(o.get("filed_at") or o.get("generated_at") or "")
                if o["id"] != i["id"] and t and since_park and t > since_park and rx.search(str(o.get("title", ""))):
                    return "due", f"{o['id']} filed matching /{c['filed']}/"
            pending.append(f"filed /{c['filed']}/")
        elif "after" in c:
            d = ts(str(c["after"]) + ("" if "T" in str(c["after"]) else "T00:00:00+00:00"))
            if d is None:
                return "unwatched", f"bad wake date {c['after']!r}"
            if now >= d:
                return "due", f"review date {c['after']} reached"
            pending.append(f"after {c['after']}")
        else:
            return "unwatched", f"unknown wake condition {c!r}"
    return "watched", "wakes on: " + "; ".join(pending)


def taken(i, q, now):
    """The automated part that will move this review or escalated item, or None. Each part is asked with its own selection
    rule, so this cannot drift from what they do. Before 2026-12-22 every such item was called "review: the tier, then the
    Claude shift": 15 waited 1 to 12 days that no part selected, 10 of them with nothing at all that could move them."""
    import pr_sync as PS, tier as T1
    one = {"items": [i]}
    if T1.candidates(one) or T1.code_prs(one) or (i.get("status") == "escalated" and i.get("code")):   # the last: tier.retry_code
        return "tier"
    if PS.watched(i) and PS.pr_number(i):
        return f"pr-sync, once a person merges or closes PR #{PS.pr_number(i)}"
    return "drain" if drains(i, q, now) else None


def drains(i, q, now):
    """Whether worker/drain.py will move this experiment run, by its own rule (within WAIT_D days: the longest any of its rules waits)."""
    import drain as D
    return any(m[0] == i["id"] for g in D.plan_runs(q, lambda x: "same" if x is i else None, now + dt.timedelta(days=D.WAIT_D)) for m in g)


def lanes(q, now=None):
    import dispatch_experiments as DE, split as S
    now = now or Q.now()
    items = q["items"]
    by = {i["id"]: i for i in items}
    ready = {i["id"] for i in Q.ready(q, now)}
    cand = {i["id"] for i in S.candidates(q)}
    out = {}

    def lane(i):
        st, nxt = i["status"], str(i.get("next") or "")
        if st == "done":
            return None, ""
        if st == "waiting on the owner":
            r = (i.get("runs") or [{}])[-1].get("result", "")
            cat = T.owner_only(r) or T.owner_only(nxt.lower()) or ("owner-hold" if HOLD.search(nxt) else None)
            return ("owner-only", cat) if cat else ("orphan", "waiting on the owner with no owner-only category")
        if st in ("review", "escalated"):
            import drain as D
            by_whom = taken(i, q, now)
            r = (i.get("runs") or [{}])[-1]
            if by_whom == "drain" and D.waits(i):   # nothing is late: it comes back by itself
                return "blocked", f"waits for data; worker/drain.py starts it again every {D.WAIT_D} days"
            if by_whom:
                return "review", f"{st}: {by_whom}"
            return "orphan", f"{st} after {r.get('outcome')!r}: " + (
                "runs again only if its code changes, and it has no goal to cut again" if i.get("experiment") else "no automated part takes it")
        if st == "proposed":
            return "gate", ""
        if st in ("in progress", "scheduled"):
            return st, ""
        if st == "parked":
            w = wake_state(i, by, items, now)
            if w:
                return {"due": "wake", "watched": "parked", "unwatched": "orphan"}[w[0]], w[1]
            r = (i.get("runs") or [{}])[-1]
            if r.get("outcome") == "resplit" and i.get("split_from"):
                p = by.get(i["split_from"])
                if p and p["status"] != "done":
                    return "parked", f"resplit: parent {p['id']} is {p['status']}"
                return "parked", "resplit: parent finished"
            why = r.get("result") or nxt
            return ("parked", why[:80]) if why.strip() else ("orphan", "parked with no recorded reason")
        if st == "blocked" or (st == "open" and any(by.get(b, {}).get("status") != "done" for b in i.get("blocked_by", []))):
            # a parked goal the splitter still cuts can yet be achieved (parked -> done), so it is a live blocker (K265 behind K260)
            dead = [b for b in i.get("blocked_by", []) if by.get(b, {}).get("status") in ("parked", None) and not S.failed_leaf(by.get(b, {}))]
            return ("orphan", f"blocked by parked or missing {dead}") if dead else ("blocked", ",".join(i.get("blocked_by", [])))
        if st == "open":
            n = (i.get("experiment") or {}).get("name", "")
            if re.fullmatch(r"[a-z0-9_]+", n) and os.path.isfile(os.path.join(os.path.dirname(HERE), "experiments", n + ".py")):
                if DE.moot(q, i):
                    goal = by[i["split_from"]]
                    return ("review", f"drain: its goal {goal['id']} is done") if drains(i, q, now) else (
                        "orphan", f"its goal {goal['id']} is {goal['status']}: the dispatcher does not start it")
                return "worker", "experiment"   # worker/dispatch_experiments.py starts it from the idle job (K89 was shown as claude work)
            if i["id"] in ready:
                return "worker", Q.job_type(i) or ""
            if i["id"] in cand:
                return "splitter", ""
            if HOLD.search(nxt) or T.owner_only(nxt.lower()):
                return "owner-only", T.owner_only(nxt.lower()) or "owner-hold"
            t = i.get("touches") or []
            if i.get("needs") == "free" and t and all(isinstance(x, str) and FILE.fullmatch(x) for x in t):
                # K192 (2026-12-08..09): filed worker-sized, naming its files, but with no code/targets spec, so ready()
                # never offered it and it read as "not worker-sized". Say what is missing instead.
                return "claude", "no job spec, names only files: worker-sized with one?"
            return "claude", "split tried: not worker-sized" if i.get("split_tried") else "no job type fits"
        return "orphan", f"unknown status {st!r}"

    for i in items:
        ln, why = lane(i)
        if ln is None:
            continue
        s = since(i)
        age = round((now - s).total_seconds() / 86400, 1) if s else None
        stale = ln in LIMIT_DAYS and age is not None and age > LIMIT_DAYS[ln]   # undated items are counted apart, not hidden
        stale = stale or ln == "wake"   # a met wake condition is due now, whatever the item's age
        out[i["id"]] = {"lane": ln, "why": why, "age_days": age, "stale": stale, "value": i.get("value"),
                        "title": i.get("title", "")[:90]}
    return out


def flow(q, now=None, days=7):
    """Finished vs. created in the last `days`: does the backlog shrink?"""
    now = now or Q.now()
    cut = now - dt.timedelta(days=days)
    made = sum(1 for i in q["items"] if (ts(i.get("filed_at") or i.get("generated_at") or "") or now) >= cut
               and (i.get("filed_at") or i.get("generated_at")))
    # done items whose last event falls in the window (older events carry no 'to': counting r['to'] == 'done' found 38 of 145)
    fin = sum(1 for i in q["items"] if i["status"] == "done" and i.get("runs") and (ts(i["runs"][-1].get("at") or "") or cut) > cut)
    return {"days": days, "created": made, "finished": fin}


REVIEW_SEEN = 1500   # worker/tier.py:357 hands the code reviewer item["next"][:1500]; the rest of a spec is unseen


def long_specs(q, L):
    """Worker-lane items whose spec runs past what the code reviewer reads. K199's test-file instruction sat past char
    1500, so the reviewer rejected PRs #458/#459 twice for 'an unrequested test' (2026-12-09/10); K163 the same (12-05)."""
    by = {i["id"]: i for i in q["items"]}
    return sorted(k for k, v in L.items() if v["lane"] == "worker" and v["why"] != "experiment"
                  and len(str(by[k].get("next") or "").split(" PREVIOUS ATTEMPT REJECTED")[0]) > REVIEW_SEEN)


def report(q, now=None):
    L = lanes(q, now)
    rows = sorted(L.items(), key=lambda kv: (kv[1]["lane"] != "orphan", not kv[1]["stale"], -(kv[1]["age_days"] or 0)))
    counts = {}
    for v in L.values():
        counts[v["lane"]] = counts.get(v["lane"], 0) + 1
    orphans = [k for k, v in L.items() if v["lane"] == "orphan"]
    stale = [k for k, v in L.items() if v["stale"]]
    undated = [k for k, v in L.items() if v["age_days"] is None and v["lane"] != "parked"]
    f = flow(q, now)
    lines = [f"lanes: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])),
             f"last {f['days']} days: {f['created']} items created, {f['finished']} finished",
             f"orphans {len(orphans)}, stale {len(stale)}, undated (no run, no filed date) {len(undated)}: {' '.join(sorted(undated))}"]
    for k, v in rows:
        if v["lane"] == "orphan" or v["stale"]:
            lines.append(f"  {'ORPHAN' if v['lane'] == 'orphan' else 'WAKE  ' if v['lane'] == 'wake' else 'STALE '} {k:<6} {v['lane']:<11} {str(v['age_days']):>5}d  "
                         f"{v['why'][:60]} | {v['title'][:60]}")
    gap = sorted(k for k, v in L.items() if v["why"].startswith("no job spec"))
    if gap:
        lines.append(f"no job spec, files named (Claude shift: give a code or targets spec if worker-sized): {' '.join(gap)}")
    long = long_specs(q, L)
    if long:
        lines.append(f"spec longer than the code reviewer reads ({REVIEW_SEEN} chars; shorten it to the point): {' '.join(long)}")
    return "\n".join(lines), L, orphans, stale


def main(a):
    q = json.load(open(a[0]))
    text, L, orphans, stale = report(q)
    print(text)
    if "--json" in a:
        json.dump(L, open(a[a.index("--json") + 1], "w"), indent=1)
    return 1 if orphans or stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
