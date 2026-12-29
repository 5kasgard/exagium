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
    vs = result.get("verdicts") if isinstance(result, dict) else None
    if not isinstance(vs, dict) or not vs:
        return {"verdict": "invalid", "why": "no verdicts dict in result"}
    rows = {r["name"]: r for r in ROWS}
    for name, row in rows.items():
        if name not in vs:
            return {"verdict": "invalid", "why": f"no verdict recorded for {name}"}
        if vs[name] != verdict(row):
            return {"verdict": "fails",
                    "why": f"{name}: run() recorded {vs[name]!r}, verdict() on the row says {verdict(row)!r}"}
    bad = [n for n, v in vs.items() if v not in ("keep", "merge", "archive")]
    # a -deploy.yml row with no shape twin is not a merge candidate: it must be 'keep'
    dep = [n for n, v in sorted(vs.items())
           if n.endswith("-deploy.yml") and (n not in rows or not rows[n]["shape_twin"]) and v != "keep"]
    if bad or dep:
        return {"verdict": "fails",
                "why": f"verdict words outside keep/merge/archive: {bad}; -deploy.yml rows without a shape "
                       f"twin that are not 'keep': {dep}"}
    return {"verdict": "holds", "why": f"{len(vs)} rows rechecked with verdict(), all agree; every word is "
                                       f"keep/merge/archive and -deploy.yml rows without a shape twin keep"}
