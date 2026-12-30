"""Splitter type-rule predicate replay (GPT #367, 2026-12-30): would one narrow change to the type rule reach real splitter
runs? Model-free and read-only; selection only, as experiments/splitter_selection_replay.py.

The predicate: a goal that worker/split.py splittable() refuses only for its classifier type is admitted if one of its
earlier children landed (a merged PR, a verdict or a solved result) before the slot, read from that slot's queue. Goals
refused for type with no landed child are the comparison group, so selection bias is visible.
"""
import collections, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import splitter_selection_replay as SR  # noqa: E402

FROM = "2026-12-24"     # after the 2026-12-23 splittable change: the replay reproduces 172 of 173 real asks (K686)

PLAN = ("At each real splitter run time in experiments/data/splitter_slots_20261213_20261230.json, with the queue as it "
        "stood (experiments/splitter_selection_replay: same queue read, reasons, ranking, owner-feedback skip and 6-parent "
        "cap), take the goals whose only reason not to be asked is the type rule. A goal is admitted by the predicate if "
        "at least one item split from it has a run before the slot whose outcome is 'merged', 'verdict' or 'solved', "
        "'confirm' saying merged, or 'decide_done' recording 'PR #N merged' (never 'not merged' or 'unmerged'): a "
        "landed child. Per admitted goal the record of its children at the last slot is reported (children, landed, "
        "held as 'files a person merges'), and goals that move between groups are listed. Admitted goals join the baseline candidates and the "
        "first 6 are taken. Type-refused goals with no landed child are the comparison group (they enter only under the "
        "full type relaxation). Reported: admitted goals and their evidence (child, run time, result text), per goal the "
        "first slot it is admitted and its first asked slot in the top 6, slots where an admitted goal enters, goals it "
        "displaces, and the same for the comparison group under the full relaxation. An observed ask is a splitter commit "
        "within 30 minutes of a slot; asked slots before 2026-12-24 are reported apart because the replay reproduces "
        "real asks there only in part. Rule: invalid with fewer than 1,000 readable slots. holds if at least one "
        "admitted goal enters the first 6 of a slot from 2026-12-24 that made a real ask: the narrow predicate reaches "
        "real calls. fails otherwise: the predicate adds no selection under real runs in this window. Neither verdict "
        "says a call would have been spent (budget at the slot is not observed), that a child would follow, or that "
        "the landed child was a relevant, independently checked outcome; the evidence lines are listed for that check.")

LANDED = ("merged", "verdict", "solved")
MERGED = re.compile(r"(?<![A-Za-z])(?<!not )(?<!un)merged\b")      # 'merged', never 'not merged' or 'unmerged'
PR_MERGED = re.compile(r"PR #\d+ (?:\(squash\) )?(?:squash-)?merged")
HELD = "files a person merges"


def landed(r):
    """A run that records a landed outcome: merged/verdict/solved, a 'confirm' saying merged, or a 'decide_done' that
    records a PR merge (pr-sync, reconciliation and owner merges are written that way)."""
    res, o = str(r.get("result") or ""), r.get("outcome")
    return (o in LANDED or (o == "confirm" and bool(MERGED.search(res)))
            or (o == "decide_done" and bool(PR_MERGED.search(res)) and bool(MERGED.search(res))))


def landed_children(q, t):
    """{goal id: [(child id, run time, result text)]} for children with a landed run at or before t."""
    out = collections.defaultdict(list)
    for c in q.get("items", []):
        g = c.get("split_from")
        if not g:
            continue
        for r in c.get("runs") or []:
            at = SR._ts(r["at"]) if r.get("at") else None
            if not at or at > t:
                continue
            if landed(r):
                out[g].append((c["id"], r["at"], str(r.get("result") or "")[:200]))
                break
    return out


def run(times=None, queue_at=None, ev=None, revs=None):
    times = SR.slots() if times is None else times
    qs = None
    if queue_at is None:
        qs = SR.R.Queues()
        queue_at = qs.at
    ev = SR.R.events() if ev is None else ev
    pairs = SR.revs_for(times) if revs is None else revs
    asked = SR.asks_by_slot([t for t, _ in pairs], ev)
    rows, evidence, last_q = [], {}, None
    for k, (t, rev) in enumerate(pairs):
        q = queue_at(rev) if rev else None
        if not q:
            continue
        last_q = q
        cons, skip = SR.considered(q, t)
        base = [g for g, rs in cons.items() if not rs and g not in skip]
        type_only = [g for g, rs in cons.items() if rs == {"type"} and g not in skip]
        land = landed_children(q, t)
        admitted = [g for g in type_only if land.get(g)]
        others = [g for g in type_only if not land.get(g)]
        for g in admitted:
            evidence.setdefault(g, land[g][0])
        b6 = SR.ranked(q, base)[:SR.MAX_PARENTS]
        p6 = SR.ranked(q, base + admitted)[:SR.MAX_PARENTS]
        f6 = SR.ranked(q, base + type_only)[:SR.MAX_PARENTS]
        rows.append({"at": t.isoformat(), "rev": rev[:10], "asked": sorted(asked.get(k, ())), "baseline": b6, "predicate": p6, "type_off": f6,
                     "admitted": sorted(admitted), "comparison": sorted(others)})
    record = {}
    if rows and last_q:
        for g in evidence:
            kids = [c for c in last_q["items"] if c.get("split_from") == g]
            record[g] = {"children": len(kids), "landed": sum(any(landed(r) for r in c.get("runs") or []) for c in kids),
                         "held_for_a_person": sum(any(HELD in str(r.get("result") or "") for r in c.get("runs") or [])
                                                  for c in kids)}
    if qs:
        qs.close()

    def summary(name, group):
        enter, first_adm, first_ask, disp, asked_slots = (collections.Counter(), {}, {}, collections.Counter(),
                                                          collections.Counter())
        for r in rows:
            for g in r[group]:
                first_adm.setdefault(g, r["at"])
            fresh = set(r[name]) - set(r["baseline"])
            if name == "type_off":
                fresh &= set(r["comparison"])
            enter.update(fresh)
            if r["asked"] and fresh:
                disp.update(set(r["baseline"]) - set(r[name]))
                for g in fresh:
                    asked_slots["from_dec24" if r["at"] >= FROM else "before_dec24"] += 1
                    if r["at"] >= FROM:
                        first_ask.setdefault(g, r["at"])
        return {"goals": sorted(first_adm), "first_seen": first_adm, "enters_top6_slots": dict(enter),
                "first_asked_slot_from_dec24": first_ask, "goal_entries_in_asked_slots": dict(asked_slots),
                "displaced_in_asked_slots": dict(disp)}

    return {"slots": len(rows), "predicate": summary("predicate", "admitted"), "comparison": summary("type_off", "comparison"),
            "evidence": {g: {"child": c, "at": a, "result": res, **record.get(g, {})} for g, (c, a, res) in sorted(evidence.items())},
            "moved_groups": sorted(set(evidence) & {g for r in rows for g in r["comparison"]}),
            "slot_rows": rows}


def rule(r):
    if r["slots"] < 1000:
        return {"verdict": "invalid", "why": f"only {r['slots']} readable slots (need 1000)"}
    p, c = r["predicate"], r["comparison"]
    reached = p["first_asked_slot_from_dec24"]
    say = (f"admitted by a landed child: {', '.join(p['goals']) or 'none'}; entering asked slots from Dec 24: "
           f"{', '.join(f'{g} (first {a[:16]})' for g, a in sorted(reached.items())) or 'none'}; comparison group "
           f"(type-refused, no landed child): {len(c['goals'])} goals, {len(c['first_asked_slot_from_dec24'])} reach an "
           f"asked slot from Dec 24 under the full type relaxation")
    say += ("; record of admitted goals (children, landed, held for a person): "
            + ", ".join(f"{g} {e.get('children')}/{e.get('landed')}/{e.get('held_for_a_person')}" for g, e in r["evidence"].items())
            + ". This shows the predicate reaches real calls, not that it picks better goals than the comparison group")
    if reached:
        return {"verdict": "holds", "why": f"the narrow type predicate reaches real splitter runs: {say}"}
    return {"verdict": "fails", "why": f"the narrow type predicate reaches no real splitter run: {say}"}
