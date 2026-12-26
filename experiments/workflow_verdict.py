"""Workflow verdict: keep, merge or archive each workflow file, from hand-written rows (no network, no secrets)."""

import datetime as dt
import re

PLAN = """Verdict per workflow file, from its row {name, idle_days, refs, named_by_open_item, shape_twin}.
archive = no run in 14 days AND no code reference AND no open or parked item naming it.
merge = same job shape as another workflow, differing only by target (the 7 *-deploy.yml).
keep = otherwise. Pure: the rows below are hand-written, so nothing is read from the network or the repository."""

ROWS = [
    {"name": "old-report.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "a-deploy.yml", "idle_days": 1, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "live.yml", "idle_days": 1, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "anchor-test.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "record-e2e.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "bench.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "bench2.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "bench3.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "bench4.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "bench5.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "transfer.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
]
IDLE_ARCHIVED = ("anchor-test.yml", "record-e2e.yml", "bench.yml", "bench2.yml", "bench3.yml",
                 "bench4.yml", "bench5.yml", "transfer.yml")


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
    """Known verdicts: each *-deploy.yml row is keep (no code refs, but the only deploy path) and each
    named idle row with no reference and no open item is archive; anything else fails, naming the first mismatch."""
    v = result.get("verdicts", {})
    rows = {r["name"]: r for r in ROWS}
    want = {name: "keep" for name in rows if name.endswith("-deploy.yml")}
    want.update({name: "archive" for name in IDLE_ARCHIVED})
    for name in sorted(want):
        if v.get(name) != want[name]:
            return {"verdict": "fails", "why": f"{name}: verdict {v.get(name)!r}, expected {want[name]}"}
    return {"verdict": "holds", "why": "; ".join(f"{n}={v[n]}" for n in sorted(v))}
