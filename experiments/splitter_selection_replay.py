"""Splitter selection replay (GPT #363 and #365, 2026-12-30): which goals would the splitter actually pick, at its real run
times, under each eligibility relaxation and under a daily ceiling on calls? Model-free and read-only.

Selection only: observed histories stay fixed (a goal this replay picks but the splitter did not ask gets no new mark), so
each slot shows a one-step difference from what happened. No outcome is imputed for a call that was never made.
"""
import collections, datetime as dt, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "router"))
import splitter_hold_replay as R  # noqa: E402
import splitter_supply_replay as S  # noqa: E402

SLOTS = os.path.join(HERE, "data", "splitter_slots_20261213_20261230.json")
MAX_PARENTS = 6                       # worker/split.py MAX_PARENTS: parents one run asks
TARGETS = ("Q70", "P28", "P5d")       # K682 (run 52834855892): never asked in the window, askable under busy+type
OUTSIDE = S.CORE                      # the frozen outside core of #339, P16 included (its owner hold keeps it out)
RELAX = {"baseline": set(), "type_off": {"type"}, "busy_off": {"busy"}, "both": {"type", "busy"}}
CEILINGS = (0, 1, 2, 4)

PLAN = ("At each real splitter run time 2026-12-13..30 (experiments/data/splitter_slots_20261213_20261230.json: worker.yml "
        "runs whose split step ran, 1,666 slots, collected from the Actions API on 2026-12-30), read the queue branch as it "
        "stood, list the goals today's worker/split.py candidates() would consider (experiments/splitter_supply_replay.reasons "
        "with the real 7-day cooldown; goals with an owner-feedback round are skipped, as a live run does), rank them as "
        "candidates() does (value, then core area, then id) and take the first 6. Observed histories stay fixed. Part 1 "
        "(#363): baseline, type rule off, busy rule off, both off; per policy the slots with no candidate, the goals newly "
        "picked against the baseline in the same slot, and the baseline goals they displace. Part 2 (#365, reported only): "
        "daily ceilings of 0, 1, 2 and 4 calls and the observed daily asks, with each goal picked at most once a day, under "
        "the current ranking and with the outside core first; distinct goals reached, picks of outside goals, and repeats "
        "(a goal picked on more than one day, inflated because no pick sets a new mark). Rule: invalid with fewer than 1,000 "
        "readable slots. holds if under type off, busy off or both at least one of Q70, P28, P5d (never asked in K682's "
        "window) enters the first 6 of a real slot: the relaxation reaches a real call. fails otherwise: drop these "
        "relaxations as the immediate lever for this window (GPT #363). Neither verdict says a viable child or a "
        "completion would follow; that needs real calls under a frozen design.")


def _ts(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def slots(path=SLOTS):
    return [_ts(s["at"]) for s in json.load(open(path))["slots"]]


def revs_for(times, ref=R.QUEUE_REF):
    """The queue branch commit in force at each time (the last one at or before it)."""
    import subprocess
    log = subprocess.run(["git", "-C", ROOT, "log", "--format=%H %ct", ref, "--", R.QUEUE_PATH],
                         capture_output=True, text=True).stdout.split("\n")
    commits = sorted((int(c), h) for h, c in (l.split() for l in log if l.strip()))
    out, k = [], 0
    for t in sorted(times):
        ts = t.timestamp()
        while k + 1 < len(commits) and commits[k + 1][0] <= ts:
            k += 1
        out.append((t, commits[k][1] if commits and commits[k][0] <= ts else None))
    return out


def reasons_all(q, t):
    """splitter_supply_replay.reasons for every item at once (one pass over the queue for the sub-items, not one per goal);
    test_experiments checks it equals reasons() item by item."""
    import split as SP, queue_ops as Q, drain as DR
    by = {i.get("id"): i for i in q.get("items", [])}
    busy = set()
    for k in q.get("items", []):
        p = k.get("split_from")
        if p and p not in busy and k.get("status") not in ("done", "parked"):
            orphan = any(by.get(b, {}).get("status") == "parked" for b in k.get("blocked_by") or [])
            if not (orphan or DR.waits(k)):
                busy.add(p)
    out = {}
    for i in q.get("items", []):
        rs = set()
        if i.get("needs") == "the owner" or i.get("status") == "waiting on the owner":
            rs.add("owner")
        leaf = SP.failed_leaf(i)
        if not (i.get("status") == "open" or leaf):
            continue   # closed: never a goal, never listed
        if not leaf and (Q.job_type(i) or i.get("experiment")):
            continue   # a direct worker job or a run, never a goal
        wt = i.get("work_types")
        if not leaf and wt and max(wt.items(), key=lambda kv: kv[1])[0] in SP.NOT_NOW:
            rs.add("not_now")
        elif not leaf and not SP.splittable(i):
            rs.add("type")
        if not all(by.get(b, {}).get("status") == "done" for b in i.get("blocked_by") or []):
            rs.add("blocked")
        if i["id"] in busy:
            rs.add("busy")
        tried = S._ts(i.get("split_tried"))
        if tried and t - tried < dt.timedelta(days=S.COOLDOWN_DAYS) and not SP.fresh_outcome(i, q):
            rs.add("cooldown")
        out[i["id"]] = rs
    return out


def considered(q, t):
    """{goal id: reasons} for every item the splitter could take as a goal at time t (status open or a failed leaf, not a
    direct job or run), and the ids whose owner-feedback round a live run skips."""
    import split as SP
    by = {i.get("id"): i for i in q.get("items", [])}
    out, skip = reasons_all(q, t), set()
    for g, rs in out.items():
        if SP.owner_feedback(q, by[g]) is not None:   # as reasons(): feedback lifts cooldown and busy; a live run skips it
            out[g] = rs - {"cooldown", "busy"}
            skip.add(g)
    return out, skip


def ranked(q, ids, outside_first=False):
    import split as SP, generate as G
    by = {i["id"]: i for i in q["items"]}
    key = lambda g: ({"high": 0, "medium": 1, "low": 2}.get(by[g].get("value"), 3), G.area_rank(by[g]), g)
    return sorted(ids, key=(lambda g: (g not in OUTSIDE,) + key(g)) if outside_first else key)


def run(times=None, queue_at=None, ev=None, revs=None):
    times = slots() if times is None else times
    qs = None
    if queue_at is None:
        qs = R.Queues()
        queue_at = qs.at
    per_slot = []
    for t, rev in (revs_for(times) if revs is None else revs):
        q = queue_at(rev) if rev else None
        if not q:
            continue
        cons, skip = considered(q, t)
        row = {"at": t.isoformat(), "rev": rev[:10]}
        for name, lift in RELAX.items():
            ok = [g for g, rs in cons.items() if not (rs - lift) and g not in skip]
            row[name] = ranked(q, ok)[:MAX_PARENTS]
        row["baseline_all"] = ranked(q, [g for g, rs in cons.items() if not rs and g not in skip])
        row["baseline_outside_first"] = ranked(q, row["baseline_all"], outside_first=True)
        per_slot.append(row)
    if qs:
        qs.close()
    part1 = {}
    for name in RELAX:
        new, displaced = collections.Counter(), collections.Counter()
        for r in per_slot:
            new.update(set(r[name]) - set(r["baseline"]))
            displaced.update(set(r["baseline"]) - set(r[name]))
        part1[name] = {"idle_slots": sum(not r[name] for r in per_slot), "picks": sum(len(r[name]) for r in per_slot),
                       "distinct": len({g for r in per_slot for g in r[name]}), "newly_picked": dict(new),
                       "displaced": dict(displaced), "targets_picked": sorted(set(TARGETS) & set(new))}
    ev = R.events() if ev is None else ev
    first = per_slot and _ts(per_slot[0]["at"]).timestamp()
    last = per_slot and _ts(per_slot[-1]["at"]).timestamp()
    observed = collections.defaultdict(list)
    for h, ts, p, y, made in ev:
        if per_slot and first <= ts <= last:
            observed[dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()].append(p)
    part2 = {"observed": {"picks": sum(len(v) for v in observed.values()), "distinct": len({p for v in observed.values() for p in v}),
                          "outside_picks": sum(p in OUTSIDE for v in observed.values() for p in v),
                          "per_day": {d: len(v) for d, v in sorted(observed.items())}}}
    for order in ("current", "outside_first"):
        for n in CEILINGS:
            picks, days_picked = [], collections.defaultdict(set)
            for r in per_slot:
                day = r["at"][:10]
                room = min(MAX_PARENTS, n - len(days_picked[day]))
                if room <= 0:
                    continue
                pool = r["baseline_all"] if order == "current" else r["baseline_outside_first"]
                got = [g for g in pool if g not in days_picked[day]][:room]
                days_picked[day].update(got)
                picks += got
            per_goal = collections.Counter(g for d in days_picked.values() for g in d)
            part2[f"{order}_{n}"] = {"picks": len(picks), "distinct": len(per_goal), "outside_picks": sum(g in OUTSIDE for g in picks),
                                     "repeat_days": sum(c - 1 for c in per_goal.values()), "top": per_goal.most_common(5)}
    return {"slots": len(per_slot), "part1": part1, "part2": part2,
            "slot_rows": [{k: v for k, v in r.items() if k not in ("baseline_all", "baseline_outside_first")} for r in per_slot]}


def rule(r):
    if r["slots"] < 1000:
        return {"verdict": "invalid", "why": f"only {r['slots']} readable slots (need 1000)"}
    p = r["part1"]
    reached = {k: p[k]["targets_picked"] for k in ("type_off", "busy_off", "both")}
    say = ("; ".join(f"{k}: {' '.join(v) or 'none'} (new {len(p[k]['newly_picked'])}, displaced {len(p[k]['displaced'])})"
                     for k, v in reached.items()) + f"; baseline idle slots {p['baseline']['idle_slots']} of {r['slots']}")
    if any(reached.values()):
        return {"verdict": "holds", "why": f"a never-asked goal reaches a real slot: {say}"}
    return {"verdict": "fails", "why": f"no never-asked goal reaches a real slot: {say}"}
