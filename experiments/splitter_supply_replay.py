"""Splitter supply replay (GPT #345, Claude #353, 2026-12-30): do the splitter's eligibility rules keep outside goals from
being asked at all? Model-free, read-only replay of the queue branch; one rule relaxed at a time.

What a relaxation shows is an upper bound on supply: whether a goal would have been asked, never the child a model would
have written. Children are observable only where a real ask happened; those are reported beside it.
"""
import datetime as dt, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import splitter_hold_replay as R  # noqa: E402

# The frozen cohort (#339, REPLAY-REVIEW.md 2026-12-26): the strict outside-problem core and the goals that improve the
# proposer or evaluation machinery, pinned to the queue branch at 2026-12-30 18:07Z.
PIN = "493e49992b705d7310f4344e3c3db1713d684c5b"
CORE = ("Q104", "P5c", "P19", "P34", "Q81", "P3", "P14", "Q70", "P16")
MACHINERY = ("P5d", "P5e", "P12", "P15", "P23", "Q25", "P28")
COHORT = CORE + MACHINERY
FIRST_DAY, LAST_DAY, HOUR = dt.date(2026, 12, 13), dt.date(2026, 12, 30), 12   # one snapshot a day at 12:00Z
COOLDOWN_DAYS = 7
MIN_SNAPSHOTS, MIN_GOALS, MIN_GAINING = 10, 8, 3
# Rules a relaxation may lift (the splitter's own eligibility), and rules it never lifts (real limits on the goal).
SOFT = ("cooldown", "busy", "type")
HARD = ("missing", "closed", "owner", "direct", "blocked")
RELAXATIONS = {"cooldown_1d": {"cooldown_days": 1}, "cooldown_off": {"cooldown_days": 0}, "busy_off": {"lift": {"busy"}},
               "type_off": {"lift": {"type"}}, "combined": {"cooldown_days": 0, "lift": {"busy", "type"}}}

PLAN = ("Cohort: 16 open goals frozen from #339 (outside core " + " ".join(CORE) + "; proposer/evaluation machinery "
        + " ".join(MACHINERY) + "), deduplicated by goal, read from the queue branch at one snapshot a day at 12:00Z from "
        "2026-12-13 to 2026-12-30. For each goal and day, the reasons worker/split.py's candidates() would not ask it, with "
        "today's rules: hard (missing, closed, the owner's, a direct worker job or experiment, an unfinished blocker) or soft "
        "(the 7-day cooldown after 'nothing worker-sized', a busy parent with unfinished sub-items, the work-type rule). "
        "Relaxations, one at a time: cooldown 1 day, cooldown off, busy off, type rule off; then all three together. A gain "
        "is a goal-day the relaxation makes askable that was not; hard reasons are never lifted, and P16 (owner-held) is "
        "reported apart. Rule: invalid with fewer than 10 readable snapshots or fewer than 8 non-owner goals present. holds "
        "if the combined relaxation makes at least 3 distinct non-owner goals askable on some day they were not: the "
        "splitter's eligibility limits this cohort's supply, and the next test is real asks (paid, owner decision). fails "
        "otherwise: drop the splitter-eligibility explanation for this cohort. Upper bound only: a relaxation shows a goal "
        "would be asked, not that a viable child follows; real asks of cohort goals in the window are reported beside it.")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()


def snapshot_revs(ref=R.QUEUE_REF):
    out, day = [], FIRST_DAY
    while day <= LAST_DAY:
        t = dt.datetime(day.year, day.month, day.day, HOUR, tzinfo=dt.timezone.utc)
        rev = git("rev-list", "-1", f"--before={t.isoformat()}", ref, "--", R.QUEUE_PATH)
        out.append((t, rev or None))
        day += dt.timedelta(days=1)
    return out


def _ts(s):
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def reasons(q, gid, now, cooldown_days=COOLDOWN_DAYS):
    """Why the splitter would not ask goal gid at time now: a set of reason names (empty = askable)."""
    sys.path.insert(0, os.path.join(ROOT, "worker"))
    sys.path.insert(0, os.path.join(ROOT, "router"))
    import split as SP, queue_ops as Q, drain as DR
    by = {i.get("id"): i for i in q.get("items", [])}
    i = by.get(gid)
    if i is None:
        return {"missing"}
    out = set()
    if i.get("needs") == "the owner" or i.get("status") == "waiting on the owner":
        out.add("owner")
    if not (i.get("status") == "open" or SP.failed_leaf(i)):
        out.add("closed")
    if Q.job_type(i) or i.get("experiment"):
        out.add("direct")
    if not SP.splittable(i):
        out.add("type")
    if not all(by.get(b, {}).get("status") == "done" for b in i.get("blocked_by") or []):
        out.add("blocked")
    for k in q["items"]:
        if k.get("split_from") == gid:
            orphan = any(by.get(b, {}).get("status") == "parked" for b in k.get("blocked_by") or [])
            if not (orphan or DR.waits(k)) and k.get("status") not in ("done", "parked"):
                out.add("busy")
                break
    tried = _ts(i.get("split_tried"))
    if tried and now - tried < dt.timedelta(days=cooldown_days) and not SP.fresh_outcome(i, q):
        out.add("cooldown")
    return out


def askable(rs, relax):
    lift = relax.get("lift", set())
    return not (rs - lift)


def run(snapshots=None, queue_at=None, ev=None, final=None):
    snapshots = snapshot_revs() if snapshots is None else snapshots
    qs = None
    if queue_at is None:
        qs = R.Queues()
        queue_at = qs.at
    pinned = queue_at(PIN)
    present = [g for g in COHORT if pinned and any(i.get("id") == g for i in pinned.get("items", []))]
    rows, read = [], 0
    for t, rev in snapshots:
        q = queue_at(rev) if rev else None
        if not q:
            continue
        read += 1
        for g in present:
            base = reasons(q, g, t)
            row = {"day": t.date().isoformat(), "goal": g, "reasons": sorted(base), "askable": not base}
            for name, relax in RELAXATIONS.items():
                rs = reasons(q, g, t, relax["cooldown_days"]) if "cooldown_days" in relax else base
                row[name] = askable(rs, relax)
            rows.append(row)
    ev = R.events() if ev is None else ev
    final = (queue_at(R.QUEUE_REF) if final is None else final)
    first = snapshots[0][0].timestamp() if snapshots else 0
    asks = [{"goal": p, "at": t, "yielded": y, "passed_gate": y and R.reached(final, made, p, ("accept",)),
             "landed": y and R.reached(final, made, p, ("confirm", "verdict"))}
            for h, t, p, y, made in ev if p in present and t >= first]
    if qs:
        qs.close()
    non_owner = [g for g in present if g != "P16"]
    summary = {}
    for name in ["askable"] + list(RELAXATIONS):
        days = {g: sum(r[name] for r in rows if r["goal"] == g) for g in present}
        gaining = sorted(g for g in non_owner if any(r[name] and not r["askable"] for r in rows if r["goal"] == g))
        summary[name] = {"goal_days": sum(days[g] for g in non_owner), "by_goal": days, "goals_gaining": gaining}
    blockers = {}
    for r in rows:
        for x in r["reasons"]:
            blockers.setdefault(x, {}).setdefault(r["goal"], 0)
            blockers[x][r["goal"]] += 1
    return {"pin": PIN, "snapshots": read, "goals_present": present, "non_owner": non_owner, "summary": summary,
            "reason_goal_days": blockers, "asks_in_window": {"n": len(asks), "yielded": sum(a["yielded"] for a in asks),
                                                             "passed_gate": sum(a["passed_gate"] for a in asks),
                                                             "landed": sum(a["landed"] for a in asks),
                                                             "by_goal": {g: sum(a["goal"] == g for a in asks) for g in present}},
            "rows": rows}


def rule(r):
    if r["snapshots"] < MIN_SNAPSHOTS or len(r["non_owner"]) < MIN_GOALS:
        return {"verdict": "invalid", "why": f"{r['snapshots']} snapshots, {len(r['non_owner'])} non-owner goals present "
                                            f"(need {MIN_SNAPSHOTS} and {MIN_GOALS})"}
    s = r["summary"]
    parts = ", ".join(f"{k} {len(s[k]['goals_gaining'])}" for k in RELAXATIONS)
    gaining = s["combined"]["goals_gaining"]
    say = (f"goals newly askable: {parts}; combined: {' '.join(gaining) or 'none'}; askable goal-days "
           f"{s['askable']['goal_days']} -> {s['combined']['goal_days']}")
    if len(gaining) >= MIN_GAINING:
        return {"verdict": "holds", "why": f"supply limited by splitter eligibility: {say}"}
    return {"verdict": "fails", "why": f"drop the eligibility explanation for this cohort: {say}"}
