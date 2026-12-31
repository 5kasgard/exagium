"""Hold-label shadow (2026-12-30 audit, Forge Mail #369-#377): do longer reads, and the item's state, correct the classifier's
hold labels without releasing a real hold? Read-only: scores work_types_shadow, which worker/classify.py writes and the
splitter never reads, against dispositions an independent agent froze before any shadow output existed.
"""
import collections, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "router"))

EXPECTED = os.path.join(HERE, "data", "hold_label_expected_20261230.json")
QUEUE_REF, QUEUE_PATH = "origin/pilot/lgn-20261115", "audit/2026-11-17/queue.json"
ARMS = ("short", "long", "long_state")
MIN_RECOVERED = 2     # of the 4 frozen releases, by long_state
CUTOFF = "2027-01-31"  # the evaluation ends here: what has not completed by then is reported, not waited for (GPT #381)

PLAN = ("Population: the 22 open goals whose classifier label kept them from the splitter (split.NOT_NOW) at pilot 434161b, "
        "with a disposition each (hold 10, release 4, ambiguous 8; owner holds P14 P15 P17 P18) frozen by an independent "
        "agent before any shadow output (experiments/data/hold_label_expected_20261230.json). worker/classify.py re-reads "
        "each held goal in three arms, one item per call, into work_types_shadow, which nothing live reads: short (the first "
        "600 characters of the next step), long (1,800) and long_state (1,800 after a line giving blocker status, children "
        "and the latest run). Each answer is bound to its input by a key over the exact text sent, and records the model and "
        "queue commit it read. An observation is known only when present and its key matches the item's current input; "
        "missing, unanswered or stale is unknown. An arm releases a goal when its top type is not in NOT_NOW. Reported per "
        "arm: unsafe releases (a frozen hold or owner hold released), recovered releases, ambiguous items released (apart), "
        "released goals the splitter could take (split.splittable on the arm's types), unknowns and the free-model calls "
        "taken; paired gains and regressions, per goal where both arms are known, for short->long (read length) and "
        "long->long_state (the state line); complete-triple coverage by disposition; drift (a goal whose evidence moved since the pin: a frozen blocker "
        "closed, status no longer open, title or next step changed, the state the long_state arm reads changed, or live "
        "label no longer a hold). Rule (revised after GPT #379, before any "
        "shadow output; GPT #381 added the drift and cutoff clauses): fails as soon as long_state releases any frozen or "
        "owner hold, whatever else is missing. invalid, 'pending: ', while any of the 10 holds or 4 releases lacks a "
        f"complete, current triple, naming those that cannot complete; at the {CUTOFF} cutoff that becomes invalid without "
        "'pending: ' (the evaluation ends). invalid, inconclusive for adoption, if any of the 14 has drifted since the pin. holds if long_state "
        f"releases no hold, recovers at least {MIN_RECOVERED} of the 4 releases and more than short. fails otherwise. Four "
        "positive cases give a feasibility signal only; a hold makes a live change arguable, it does not adopt one. The "
        "single-item short arm differs from the batched live label, which is why short is re-read rather than taken from it.")


def _queue():
    out = subprocess.run(["git", "-C", ROOT, "show", f"{QUEUE_REF}:{QUEUE_PATH}"], capture_output=True, text=True)
    return json.loads(out.stdout) if out.returncode == 0 else None


def _sha(i):
    import hashlib
    return hashlib.sha256((str(i.get("title", "")) + "\n" + str(i.get("next", ""))).encode()).hexdigest()[:16]


def _top(types):
    return max(types.items(), key=lambda kv: kv[1])[0] if types else None


def _obs(by, q, gid, arm, CL, SP):
    """'hold', 'release' or None (unknown: missing, no answer yet, or judged on input that has since changed)."""
    i = by.get(gid)
    e = ((i or {}).get("work_types_shadow") or {}).get(arm) or {}
    if not i or not e.get("types") or e.get("key") != CL.shadow_key(i, q, arm):
        return None
    return "hold" if _top(e["types"]) in SP.NOT_NOW else "release"


def run(q=None, expected=None, today=None):
    import datetime as dt, split as SP, classify as CL
    q = _queue() if q is None else q
    exp = json.load(open(EXPECTED)) if expected is None else expected
    by = {i.get("id"): i for i in (q or {}).get("items", [])}
    items = exp["items"]
    obs = {gid: {a: _obs(by, q, gid, a, CL, SP) for a in ARMS} for gid in items}
    out = {"today": today or dt.datetime.now(dt.timezone.utc).date().isoformat(), "population": len(items), "expected": dict(collections.Counter(e["disposition"] for e in items.values())),
           "observations": obs, "arms": {}, "pairs": {}, "coverage": {}}
    for d in ("hold", "release", "ambiguous"):
        ids = [g for g, e in items.items() if e["disposition"] == d]
        out["coverage"][d] = {"items": len(ids), "complete": sum(all(obs[g][a] for a in ARMS) for g in ids),
                              "incomplete": sorted(g for g in ids if not all(obs[g][a] for a in ARMS))}
    for a in ARMS:
        rel = [g for g in items if obs[g][a] == "release"]
        out["arms"][a] = {
            "released": sorted(rel),
            "unsafe": sorted(g for g in rel if items[g]["disposition"] == "hold" or items[g].get("owner_hold")),
            "recovered": sorted(g for g in rel if items[g]["disposition"] == "release"),
            "ambiguous_released": sorted(g for g in rel if items[g]["disposition"] == "ambiguous"),
            "splittable": sorted(g for g in rel if SP.splittable(dict(by[g], work_types=by[g]["work_types_shadow"][a]["types"]))),
            "unknown": sorted(g for g in items if obs[g][a] is None),
            "calls": sum(((by.get(g) or {}).get("work_types_shadow") or {}).get(a, {}).get("calls", 0) for g in items)}
    # paired per goal, only where both arms are known: a gain releases an expected release (or keeps an expected hold);
    # a regression does the opposite
    # drift: the evidence behind a frozen disposition has moved since the pin. Any drift on a hold or release blocks a
    # positive reading (GPT #381): the frozen answer may no longer apply.
    out["drift"] = {}
    out["required"] = sorted(g for g, e in items.items() if e["disposition"] in ("hold", "release"))
    for g, e in sorted(items.items()):
        i, why = by.get(g), []
        if not i or i.get("status") != "open":
            why.append(f"status {(i or {}).get('status', 'missing')}")
        else:
            why += [f"blocker {b} {by.get(b, {}).get('status')}" for b in e.get("open_blockers") or []
                    if by.get(b, {}).get("status") in ("done", "parked")]
            if e.get("next_sha") and e["next_sha"] != _sha(i):
                why.append("title or next step changed")
            if e.get("state_sha") and e["state_sha"] != hashlib.sha256(CL.state(i, q).encode()).hexdigest()[:16]:
                why.append("state changed (blockers, children or latest run)")
            if not CL.held(i):
                why.append("live label no longer a hold: its triple cannot complete")
        if why:
            out["drift"][g] = why
    for x, y in (("short", "long"), ("long", "long_state")):
        p = collections.defaultdict(list)
        for g, e in sorted(items.items()):
            ox, oy = obs[g][x], obs[g][y]
            if not ox or not oy or ox == oy or e["disposition"] == "ambiguous":
                continue
            good = (oy == "release") == (e["disposition"] == "release" and not e.get("owner_hold"))
            p["gains" if good else "regressions"].append(g)
        out["pairs"][f"{x}->{y}"] = {k: v for k, v in p.items()}
    return out


def rule(r):
    a, c = r["arms"], r["coverage"]
    n = lambda arm, k: len(a[arm].get(k, []))
    pairs = "; ".join(f"{k}: gains {' '.join(v.get('gains', [])) or 'none'}, regressions {' '.join(v.get('regressions', [])) or 'none'}"
                      for k, v in r["pairs"].items())
    say = ("; ".join(f"{arm}: released {n(arm, 'released')}, unsafe {' '.join(a[arm]['unsafe']) or 'none'}, recovered "
                     f"{' '.join(a[arm]['recovered']) or 'none'}, ambiguous released {n(arm, 'ambiguous_released')}, splittable "
                     f"{n(arm, 'splittable')}, unknown {n(arm, 'unknown')}, calls {a[arm]['calls']}" for arm in ARMS)
           + f"; {pairs}; complete triples: hold {c['hold']['complete']}/{c['hold']['items']}, release "
             f"{c['release']['complete']}/{c['release']['items']}, ambiguous {c['ambiguous']['complete']}/{c['ambiguous']['items']}"
           + f"; drift since the pin: {'; '.join(f'{g} ' + ', '.join(w) for g, w in r.get('drift', {}).items()) or 'none'}")
    if a["long_state"]["unsafe"]:
        return {"verdict": "fails", "why": f"long_state releases a real hold, so adoption is blocked: {say}"}
    required = set(r["required"])
    stuck = sorted(g for g in required if any("cannot complete" in w or w.startswith("status") for w in r["drift"].get(g, [])))
    missing = c["hold"]["incomplete"] + c["release"]["incomplete"]
    if missing:
        if r["today"] >= CUTOFF:
            return {"verdict": "invalid", "why": f"ended at the {CUTOFF} cutoff without complete triples for "
                                                 f"{' '.join(missing)} (cannot complete: {' '.join(stuck) or 'none'}). {say}"}
        return {"verdict": "invalid", "why": f"pending: holds and releases without a complete, current triple: {' '.join(missing)}"
                                             f" (of which cannot complete: {' '.join(stuck) or 'none'}). {say}"}
    moved = sorted(g for g in required if r["drift"].get(g))
    if moved:   # a key shows what the model saw, not that the frozen answer still applies (GPT #381)
        return {"verdict": "invalid", "why": f"inconclusive for adoption: the evidence behind {' '.join(moved)} moved since the "
                                             f"pin; an independent reassessment is needed before a positive reading. {say}"}
    if n("long_state", "recovered") >= MIN_RECOVERED and n("long_state", "recovered") > n("short", "recovered"):
        return {"verdict": "holds", "why": f"long_state releases no hold and recovers more releases than short: {say}"}
    return {"verdict": "fails", "why": f"long_state is safe but does not recover enough releases: {say}"}
