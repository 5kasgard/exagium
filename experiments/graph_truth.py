"""P35 / P21 step 1: ten fixed dependency questions about the Forge, answered by plain Python from the record.

These answers are the ground truth that any graph tool (P21's web v0, Graphify, a later one) is scored against, so they
use no graph library and read only the raw fields: queue.json (blocked_by, informs, needs, status, touches) and the
findings register (status, severity, file, queue). Queue items K63, K64, K67, K77 and K83 tried to build pieces of
this and were parked (5 splits, 0 landed); this file replaces them.
"""
import json, os, subprocess
from collections import Counter

PLAN = ("Answer ten fixed dependency questions (QUESTIONS below) by script from the pilot branch's queue.json and "
        "audit/findings/register.jsonl at the run's commit. The answers are the truth set for P35 (Graphify vs P21 "
        "v0) and P21's timing test. Rule, fixed before the run: holds if every question returns an answer and the "
        "built-in controls agree (each item's direct dependents are a subset of its transitive ones; no answer names "
        "an id missing from the queue; the per-status counts add up to the item count); invalid otherwise. "
        "It does not grade any tool: the grading is a separate experiment, written once this truth set is on record.")

LIVE_OUT = ("done", "parked")
BRANCH = "origin/pilot/lgn-20261115"

QUESTIONS = {
    "Q1": "Which items name P11 directly in blocked_by (what P11 unlocks next)?",
    "Q2": "Which items wait on P11 at any depth through blocked_by (everything P11 unlocks)?",
    "Q3": "Which live items wait on the owner (needs 'the owner', or status 'waiting on the owner')?",
    "Q4": "Which live item has the most live items waiting on it at any depth, and which are they (what slips if it slips)?",
    "Q5": "Which live items are blocked by an item that is parked (work stuck behind a parked piece)?",
    "Q6": "Which blocked_by or informs links name an id that is not in the queue (dangling links)?",
    "Q7": "Is there any cycle in blocked_by among live items, and if so which items form it?",
    "Q8": "Which touched paths are shared by two or more live items, and by which (work that should be grouped)?",
    "Q9": "Which open high-severity findings have no live queue item carrying them?",
    "Q10": "Which five files carry the most open findings, with their counts?",
}


def live(i):
    return i.get("status") not in LIVE_OUT


def path_key(t):
    return t.split(" (")[0].strip().rstrip("/")


def dependents(items):
    """id -> sorted ids whose blocked_by names it (direct)."""
    d = {i["id"]: [] for i in items}
    for i in items:
        for b in i.get("blocked_by", []):
            if b in d:
                d[b].append(i["id"])
    return {k: sorted(v) for k, v in d.items()}


def downstream(start, dep):
    seen, todo = set(), list(dep.get(start, []))
    while todo:
        n = todo.pop()
        if n not in seen and n != start:
            seen.add(n)
            todo.extend(dep.get(n, []))
    return sorted(seen)


def find_cycle(items):
    """One cycle among live items through blocked_by, as a list of ids, or []. Iterative DFS, deterministic order."""
    nxt = {i["id"]: sorted(b for b in i.get("blocked_by", [])) for i in items if live(i)}
    colour = {}
    for root in sorted(nxt):
        if root in colour:
            continue
        stack, path = [(root, iter(nxt[root]))], [root]
        colour[root] = 1
        while stack:
            node, it = stack[-1]
            child = next((c for c in it if c in nxt), None)
            if child is None:
                colour[node] = 2; stack.pop(); path.pop()
            elif colour.get(child) == 1:
                return path[path.index(child):]
            elif child not in colour:
                colour[child] = 1; stack.append((child, iter(nxt[child]))); path.append(child)
    return []


def answer(q, register):
    items = q["items"]
    by = {i["id"]: i for i in items}
    dep = dependents(items)
    live_ids = {i["id"] for i in items if live(i)}
    a = {}
    a["Q1"] = dep.get("P11", [])
    a["Q2"] = downstream("P11", dep)
    a["Q3"] = sorted(i["id"] for i in items if live(i) and (i.get("needs") == "the owner" or i.get("status") == "waiting on the owner"))
    best = max(sorted(live_ids), key=lambda k: len([x for x in downstream(k, dep) if x in live_ids]), default=None)
    a["Q4"] = {"item": best, "waiting": [x for x in downstream(best, dep) if x in live_ids] if best else []}
    a["Q5"] = sorted(i["id"] for i in items if live(i) and any(by.get(b, {}).get("status") == "parked" for b in i.get("blocked_by", [])))
    a["Q6"] = sorted(f"{i['id']}->{b} ({kind})" for i in items for kind in ("blocked_by", "informs") for b in i.get(kind, []) if b not in by)
    a["Q7"] = find_cycle(items)
    paths = {}
    for i in items:
        if live(i):
            for t in i.get("touches", []):
                paths.setdefault(path_key(t), set()).add(i["id"])
    a["Q8"] = {p: sorted(v) for p, v in sorted(paths.items()) if len(v) > 1}

    def carried(f):
        return any(ref.split(" ")[0] in live_ids for ref in f.get("queue", []))
    a["Q9"] = sorted(f["id"] for f in register if f["status"] == "open" and f["severity"] == "high" and not carried(f))
    files = Counter(f["file"] for f in register if f["status"] == "open")
    a["Q10"] = [[f, n] for f, n in sorted(files.items(), key=lambda x: (-x[1], x[0]))[:5]]
    return a


def controls(q, a):
    items = q["items"]
    ids = {i["id"] for i in items}
    dep = dependents(items)
    bad = []
    for k in sorted(dep):
        if not set(dep[k]) <= set(downstream(k, dep)):
            bad.append(f"direct not within transitive for {k}")
    named = set(a["Q1"]) | set(a["Q2"]) | set(a["Q3"]) | set(a["Q5"]) | set(a["Q7"]) | set(a["Q4"]["waiting"])
    named |= {x for v in a["Q8"].values() for x in v}
    if named - ids:
        bad.append(f"answers name unknown ids: {sorted(named - ids)}")
    if sum(Counter(i["status"] for i in items).values()) != len(items):
        bad.append("status counts do not add up")
    return bad


def table(items):
    """Plain-text table of queue items: one row per item, with informs and touches columns (empty when absent)."""
    cols = ("id", "status", "blocked_by", "needs", "informs", "touches")
    rows = [list(cols)]
    for i in items:
        rows.append([i.get("id", ""), i.get("status", ""), ", ".join(i.get("blocked_by") or []),
                     i.get("needs") or "", ", ".join(i.get("informs") or []), ", ".join(i.get("touches") or [])])
    widths = [max(len(str(r[c])) for r in rows) for c in range(len(cols))]
    return "\n".join(" | ".join(str(r[c]).ljust(widths[c]) for c in range(len(cols))).rstrip() for r in rows)


render_table = table


def load(rev=BRANCH):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    show = lambda p: subprocess.run(["git", "show", f"{rev}:{p}"], capture_output=True, text=True, cwd=root, check=True).stdout
    sha = subprocess.run(["git", "rev-parse", rev], capture_output=True, text=True, cwd=root, check=True).stdout.strip()
    q = json.loads(show("audit/2026-11-17/queue.json"))
    reg = [json.loads(l) for l in show("audit/findings/register.jsonl").splitlines() if l.strip()]
    return q, reg, sha


def run():
    q, reg, sha = load()
    a = answer(q, reg)
    return {"pilot_commit": sha, "items": len(q["items"]), "findings": len(reg), "questions": QUESTIONS,
            "answers": a, "control_failures": controls(q, a)}


def rule(r):
    missing = [k for k in QUESTIONS if k not in r.get("answers", {})]
    if missing or r.get("control_failures"):
        return {"verdict": "invalid", "why": f"missing {missing}; controls {r.get('control_failures')}"}
    return {"verdict": "holds", "why": f"10 answers at pilot {r['pilot_commit'][:9]} ({r['items']} items, {r['findings']} findings); controls passed"}
