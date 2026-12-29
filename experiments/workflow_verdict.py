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
    if not isinstance(result, dict) or not isinstance(result.get("verdicts"), dict):
        return {"verdict": "invalid", "why": "run() output is not a dict with a 'verdicts' dict"}
    need = ("name", "idle_days", "refs", "named_by_open_item", "shape_twin")
    for row in ROWS:
        if any(k not in row for k in need):
            return {"verdict": "invalid", "why": f"row {row.get('name')!r} lacks a key"}
        if row["name"] not in result["verdicts"]:
            return {"verdict": "invalid", "why": f"no verdict for {row['name']}"}
        if result["verdicts"][row["name"]] not in ("keep", "merge", "archive"):
            return {"verdict": "invalid", "why": f"verdict {result['verdicts'][row['name']]!r} for {row['name']} is outside keep/merge/archive"}
    fails = []
    for row in ROWS:
        got = verdict(row)
        if row["name"].endswith("-deploy.yml") and got != "keep":
            fails.append(f"{row['name']} is {got}, not keep")
        idle = row["idle_days"] >= 14 and not row["refs"] and not row["named_by_open_item"]
        if idle and got != "archive":
            fails.append(f"{row['name']} is {got}, not archive")
    if fails:
        return {"verdict": "fails", "why": "; ".join(fails)}
    counts = {}
    for row in ROWS:
        counts[verdict(row)] = counts.get(verdict(row), 0) + 1
    return {"verdict": "holds", "why": f"{len(ROWS)} workflows re-derived from rows: {counts}"}
