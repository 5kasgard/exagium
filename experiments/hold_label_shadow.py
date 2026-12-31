"""Hold-label shadow (2026-12-30 audit, Forge Mail #369-#377): do longer reads, and the item's state, correct the classifier's
hold labels without releasing a real hold? Read-only: scores work_types_shadow, which worker/classify.py writes and the
splitter never reads, against dispositions an independent agent froze before any shadow output existed.
"""
import collections, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "router"))

EXPECTED = os.path.join(HERE, "data", "hold_label_expected_20261230.json")
QUEUE_REF, QUEUE_PATH = "origin/pilot/lgn-20261115", "audit/2026-11-17/queue.json"
ARMS = ("short", "long", "long_state")
MIN_COVERED = 18      # of the 22 frozen items, with all three arms
MIN_RECOVERED = 2     # of the 4 frozen releases, by long_state

PLAN = ("Population: the 22 open goals whose classifier label kept them from the splitter (split.NOT_NOW) at pilot 434161b, "
        "with a disposition each (hold 10, release 4, ambiguous 8) frozen by an independent agent before any shadow output "
        "(experiments/data/hold_label_expected_20261230.json). worker/classify.py re-reads each held goal in three arms, one "
        "item per call, into work_types_shadow, which nothing live reads: short (the first 600 characters of the next step, "
        "as the live label saw), long (1,800 characters) and long_state (1,800 characters after a line giving blocker status, "
        "children and the latest run). An arm releases a goal when its top type is not in NOT_NOW. Reported per arm: unsafe "
        "releases (a frozen hold, or an owner hold, released), recovered releases (a frozen release released), ambiguous "
        "items released, how many released goals the splitter could take (split.splittable on the arm's types), arms judged on input that has since changed (stale), and the free-model calls each arm took from the day's pool. short vs "
        "long isolates the read length at a fixed batch of one; long vs long_state isolates the state line. Rule: invalid, "
        f"'pending: ', while fewer than {MIN_COVERED} of the 22 have all three arms. fails if long_state releases any frozen or "
        f"owner hold: adoption blocked. holds if long_state releases no hold, recovers at least {MIN_RECOVERED} of the 4 "
        "frozen releases, and recovers more than short. fails otherwise. A hold says the long read with state is safe to "
        "propose for the live label; it says nothing about the work those goals would then produce.")


def _queue():
    out = subprocess.run(["git", "-C", ROOT, "show", f"{QUEUE_REF}:{QUEUE_PATH}"], capture_output=True, text=True)
    return json.loads(out.stdout) if out.returncode == 0 else None


def _top(types):
    return max(types.items(), key=lambda kv: kv[1])[0] if types else None


def run(q=None, expected=None):
    import split as SP, classify as CL
    q = _queue() if q is None else q
    exp = json.load(open(EXPECTED)) if expected is None else expected
    by = {i.get("id"): i for i in (q or {}).get("items", [])}
    items, covered = exp["items"], 0
    arms = {a: collections.defaultdict(list) for a in ARMS}
    for gid, e in sorted(items.items()):
        sh = (by.get(gid) or {}).get("work_types_shadow") or {}
        for a in ARMS:
            arms[a]["calls"].append((sh.get(a) or {}).get("calls", 0))
            if (sh.get(a) or {}).get("key") and by.get(gid) and (sh[a]["key"] != CL.shadow_key(by[gid], q, a)):
                arms[a]["stale"].append(gid)   # judged on input that has since changed; a later run re-reads it
        if all(a in sh for a in ARMS):
            covered += 1
        for a in ARMS:
            types = (sh.get(a) or {}).get("types")
            if not types:
                arms[a]["missing"].append(gid)
                continue
            if _top(types) in SP.NOT_NOW:
                arms[a]["held"].append(gid)
                continue
            arms[a]["released"].append(gid)
            if e["disposition"] == "hold" or e.get("owner_hold"):
                arms[a]["unsafe"].append(gid)
            elif e["disposition"] == "release":
                arms[a]["recovered"].append(gid)
            else:
                arms[a]["ambiguous_released"].append(gid)
            if SP.splittable(dict(by.get(gid) or {}, work_types=types)):
                arms[a]["splittable"].append(gid)
    return {"population": len(items), "covered": covered,
            "expected": dict(collections.Counter(e["disposition"] for e in items.values())),
            "arms": {a: {k: (sum(v) if k == "calls" else sorted(v)) for k, v in d.items()} for a, d in arms.items()}}


def rule(r):
    if r["covered"] < MIN_COVERED:
        return {"verdict": "invalid", "why": f"pending: {r['covered']} of {r['population']} goals have all three shadow arms "
                                             f"(need {MIN_COVERED})"}
    a = r["arms"]
    n = lambda arm, k: len(a[arm].get(k, []))
    say = "; ".join(f"{arm}: released {n(arm, 'released')}, unsafe {n(arm, 'unsafe')} {' '.join(a[arm].get('unsafe', []))}".rstrip()
                    + f", recovered {n(arm, 'recovered')} of {r['expected'].get('release', 0)}, ambiguous released "
                    f"{n(arm, 'ambiguous_released')}, splittable {n(arm, 'splittable')}, stale {n(arm, 'stale')}, "
                    f"calls {a[arm].get('calls', 0)}" for arm in ARMS)
    if n("long_state", "unsafe"):
        return {"verdict": "fails", "why": f"long_state releases a real hold, so adoption is blocked: {say}"}
    if n("long_state", "recovered") >= MIN_RECOVERED and n("long_state", "recovered") > n("short", "recovered"):
        return {"verdict": "holds", "why": f"long_state releases no hold and recovers more releases than short: {say}"}
    return {"verdict": "fails", "why": f"long_state is safe but does not recover enough releases: {say}"}
