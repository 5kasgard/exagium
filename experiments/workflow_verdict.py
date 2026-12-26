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


def table(refs_rows, runs_by_file, now, named=(), twins=()):
    """One row per workflow file: triggers, days since its last run, refs count, and verdict(row).
    refs_rows: a list of {"file", "refs", "triggers"}; runs_by_file: {file: [created_at ISO strings]}.
    named and twins are the files that have an open item naming them or a shape twin (none by default)."""
    out = []
    for r in refs_rows:
        f = r["file"]
        days = last_run_days({"workflow_runs": [{"created_at": t} for t in runs_by_file.get(f, [])]}, now)
        row = {"name": f, "idle_days": 10**9 if days is None else days, "refs": r["refs"],
               "named_by_open_item": f in named, "shape_twin": f in twins}
        out.append({"file": f, "triggers": r.get("triggers", []), "last_run_days": days,
                    "refs": len(r["refs"]), "verdict": verdict(row)})
    return out


def run():
    return {"verdicts": {r["name"]: verdict(r) for r in ROWS},
            "triggers": {r["name"]: triggers(r.get("text", "")) for r in ROWS}}


def rule(result):
    return {"verdict": "invalid", "why": "stub until the trap rows are checked"}
