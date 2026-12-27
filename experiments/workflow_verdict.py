"""Workflow verdict: keep, merge or archive each workflow file, from hand-written rows (no network, no secrets)."""

import datetime as dt
import re

PLAN = """Verdict per workflow file, from its row {name, idle_days, refs, named_by_open_item, shape_twin}.
archive = no run in 14 days AND no code reference AND no open or parked item naming it.
merge = same job shape as another workflow, differing only by target (the 7 *-deploy.yml).
keep = otherwise. Pure: the rows below are hand-written, so nothing is read from the network or the repository."""

ROWS = [
    {"name": "old-report.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "a-deploy.yml", "idle_days": 1, "refs": ["x.py"], "named_by_open_item": False, "shape_twin": True},
    {"name": "live.yml", "idle_days": 1, "refs": [], "named_by_open_item": False, "shape_twin": False},
]


def triggers(text):
    """Sorted event names under the top-level `on:` key, found by indentation (no yaml library)."""
    keys, on = [], False
    for line in text.splitlines():
        if re.match(r"^on:", line):
            rest = line.split(":", 1)[1].strip()
            if rest:
                return sorted(k.strip() for k in rest.strip("[]").split(",") if k.strip())
            on = True
            continue
        if on and line and line[0] not in " #":
            break
        m = re.match(r"^  ([A-Za-z_]+):", line)
        if on and m:
            keys.append(m.group(1))
    return sorted(keys)


def last_run_days(runs_json, now):
    """Whole days from the newest run's created_at (ISO 8601 UTC) to `now`, or None when there are no runs."""
    times = [dt.datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) for r in runs_json.get("workflow_runs", [])]
    if not times:
        return None
    return (now - max(times)).days


def verdict(row):
    if row["idle_days"] >= 14 and not row["refs"] and not row["named_by_open_item"]:
        return "archive"
    if row["shape_twin"]:
        return "merge"
    return "keep"


def run():
    return {"verdicts": {r["name"]: verdict(r) for r in ROWS},
            "triggers": {r["name"]: triggers(r.get("text", "")) for r in ROWS}}


DEPLOY = "-deploy.yml"
IDLE = ("anchor-test", "record-e2e", "bench", "bench2", "bench3", "bench4", "bench5", "transfer")
PARKED = ("bench3", "bench4", "bench5", "bench6")   # named by parked Q91


def rule(result):
    got = result.get("verdicts") if isinstance(result, dict) else None
    if not isinstance(got, dict) or not got:
        return {"verdict": "invalid", "why": "run() returned no rows"}
    names = sorted(r["name"] for r in ROWS)
    if sorted(got) != names:
        return {"verdict": "fails", "why": f"run() rows {sorted(got)} != rows {names}"}
    for row in ROWS:
        n, stem = row["name"], row["name"][:-4]
        v = verdict(row)   # the logic under test, recomputed here rather than trusted from run()
        if got[n] != v:
            return {"verdict": "fails", "why": f"{n}: run() says {got[n]!r}, verdict() says {v!r}"}
        if n.endswith(DEPLOY) and v != "keep":
            return {"verdict": "fails", "why": f"{n}: a deploy file must be keep, verdict() gives {v}"}
        if stem in IDLE and v == "archive" and (row["refs"] or row["named_by_open_item"]):
            return {"verdict": "fails", "why": f"{n}: archived while it has a code reference or names an open item"}
        if stem in PARKED and v == "archive":
            return {"verdict": "fails", "why": f"{n}: parked Q91 names it, so it must not be archive"}
    return {"verdict": "holds", "why": f"{len(ROWS)} rows match verdict() and pass the deploy, idle and parked checks"}
