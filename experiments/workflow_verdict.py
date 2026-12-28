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


def rule(result):
    v = result.get("verdicts") if isinstance(result, dict) else None
    if not isinstance(v, dict) or not v:
        return {"verdict": "invalid", "why": "no rows: run() gave no verdicts"}
    rows = {r["name"]: r for r in ROWS}
    for name, got in v.items():
        row = rows.get(name)
        if row is None:
            return {"verdict": "fails", "why": f"{name}: no row in ROWS has this name"}
        want = verdict(row)
        if want not in ("keep", "merge", "archive"):
            return {"verdict": "fails", "why": f"{name}: verdict() gives {want!r}, not keep, merge or archive"}
        if got != want:
            return {"verdict": "fails", "why": f"{name}: run gave {got!r}, verdict() of its row gives {want!r}"}
    for name, row in rows.items():
        if name.endswith("-deploy.yml") and row["shape_twin"] and v.get(name) != "merge":
            return {"verdict": "fails", "why": f"{name}: a shape twin must get merge, got {v.get(name)!r}"}
    return {"verdict": "holds", "why": f"{len(v)} rows recomputed; deploy twins get merge"}
